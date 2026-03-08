# AudioGemma: Efficient Multi-Modal Audio-Language Model Training Pipeline

AudioGemma is a modular and highly efficient training pipeline for integrating a pre-trained Audio Encoder (e.g., Whisper) with a Large Language Model (e.g., Gemma 3). It features custom FSDP2 sequence packing, dynamic batching, and an asynchronous headless remote evaluation framework.

## 🏗️ Architecture

AudioGemma is inspired by Qwen2-Audio. The model processes continuous audio and seamlessly interweaves the resulting latents into the LLM's text embeddings using standard causal masking.

```mermaid
graph TD
    A[Audio Input] --> B(Whisper Encoder)
    B -->|Strided Mel Features| C(Modality Adapter)
    
    subgraph Modality Adapter
        C1[Conv1D - Temporal Downsampling]
        C2[Gemma3RMSNorm]
        C3[SwiGLU MLP]
        C4[Gemma3RMSNorm]
        C1 --> C2 --> C3 --> C4
    end
    
    C --> C4
    
    T[Text Input 'User: <audio> What is this?'] --> E(Text Embeddings)
    
    C4 -->|Projected Latents| M{Masked Scatter}
    E --> M
    M --> L(Gemma 3 Causal LM)
    L --> O[Text Output]
```

*   **Audio Boundaries**: Audio is dynamically enclosed in learned boundaries `Audio X: <audio_bos><audio>*N<audio_eos>`. We reuse unused LLM tokens (e.g., `<reserved_0>`) for these special tokens to avoid expanding the embedding matrix, saving VRAM.
*   **Compression**: Whisper natively downsamples by 2x. Our Modality Adapter's `Conv1D` downsamples by an additional configured factor (e.g., 4x), resulting in a compact audio token footprint (8x total downsampling from raw mel frames).

---

## 📂 Repository Structure

```text
.
├── src/                        # Core modeling architectures and logic
│   ├── configuration_audio_gemma.py
│   ├── modeling_audio_gemma.py
│   └── processing_audio_gemma.py
├── scripts/                    # Utilities for data processing and evaluation
│   ├── preprocess_data.py
│   ├── run_evals.py
│   └── remote_eval_launcher.sh # Headless remote eval worker
├── helpers/
│   └── setup_model.py          # Composes Whisper + Gemma into AudioGemma
├── training/
│   ├── train.py                # Main FSDP2 Sequence Packing trainer
│   └── data_utils.py           # Collator and sequence packing samplers
└── training_configs/
    ├── config.json             # Model, dataset, and training hyperparameters
    └── accelerate_fsdp2_config.yaml
```

---

## 🚀 Step 1: Data & Model Preparation

### 1. Model Initialization
First, we must construct the combined `AudioGemma` model in three atomic steps. This safely modifies the underlying SentencePiece model to avoid expanding the embedding matrix, builds the custom processor, and finally composes the weights.

```bash
# 1. Extend the Gemma SentencePiece Tokenizer natively
python helpers/extend_tokenizer.py \
    --llm_model_id google/gemma-3-1b-pt \
    --output_dir checkpoints/audio-gemma-tokenizer

# 2. Build the AudioGemmaProcessor
python helpers/setup_processor.py \
    --tokenizer_path checkpoints/audio-gemma-tokenizer \
    --audio_model_id openai/whisper-large-v3 \
    --output_dir checkpoints/audio-gemma-processor

# 3. Compose the Model and Load Pretrained Weights
python helpers/setup_model.py \
    --llm_model_id google/gemma-3-1b-pt \
    --audio_model_id openai/whisper-large-v3 \
    --processor_path checkpoints/audio-gemma-processor \
    --output_dir checkpoints/audio-gemma-base
```

### 2. Dataset Preprocessing
We use standard NeMo JSONL manifests.
```json
{"audio_filepath": "/path/to/audio1.wav", "text": "transcription here"}
{"audio_filepath": "/path/to/audio2.wav", "text": "translation here", "src_lang": "es", "tgt_lang": "en"}
```

Convert the manifest into a highly efficient Parquet format. The script safely applies the Gemma Chat Template, tokenizes the text, masks the user prompt for SFT, and precomputes the sequence length for instant dynamic batching during training. *(Raw audio is NOT extracted here; it remains on disk to save space).*

```bash
python scripts/preprocess_data.py \
    --manifest_path data/train.jsonl \
    --model_path checkpoints/audio-gemma-base \
    --output_dir data/train_parquet \
    --text_column_name text \
    --audio_filepath_column audio_filepath
```

---

## 🏋️ Step 2: Training

Training is managed via `training/train.py` utilizing a highly optimized **Sequence Packing Sampler**. Instead of zero-padding a bunch of short audio-text conversations, the sampler plays Tetris, tightly packing multiple independent conversations into a single `max_seq_len` array. Flash Attention 2 natively handles document boundaries via reset `position_ids`.

Configure your hyperparameters in `training_configs/config.json`:
```json
{
  "model_path": "checkpoints/audio-gemma-base",
  "dataset_path": "data/train_parquet1+data/train_parquet2",
  "max_seq_len": 4096,
  "output_dir": "checkpoints/audio-gemma-finetuned",
  "per_device_train_batch_size": 1,
  "learning_rate": 2e-5,
  "num_train_epochs": 3,
  "bf16": true,
  "save_strategy": "steps",
  "save_steps": 500,
  "remove_unused_columns": false
}
```
*Tip: You can compose multiple datasets by separating paths with a `+`.*

Launch the multi-GPU FSDP2 training run:
```bash
accelerate launch \
    --config_file training_configs/accelerate_fsdp2_config.yaml \
    training/train.py \
    training_configs/config.json
```

---

## 🧪 Step 3: Asynchronous Remote Evaluation

Evaluating multi-modal models is incredibly slow. To prevent eval steps from bottlenecking your expensive GPU training cluster, AudioGemma supports **Headless Remote Evaluation**.

Every time the training node saves a checkpoint, it sends a non-blocking SSH command to a designated idle node on your network. The remote node manages an atomic queue, evaluates the checkpoint against multiple dynamic prompt templates, and logs the metrics directly back to your active WandB dashboard!

### Configuration
Simply add the remote node details to your `config.json`:
```json
{
  "remote_eval_ip": "192.168.1.100",
  "remote_eval_user": "ubuntu",
  "remote_workspace_dir": "/mnt/shared_network_drive/audio_gemma",
  "remote_env_cmd": "source .venv/bin/activate",
  "remote_eval_manifests": [
      "data/eval_asr.jsonl", 
      "data/eval_s2t.jsonl"
  ],
  "remote_eval_prompt_templates": [
      "Transcribe this audio.\n<audio>", 
      "Translate this audio from {src_lang} to {tgt_lang}.\n<audio>"
  ]
}
```

When a checkpoint is reached, `run_evals.py` calculates `BLEU`, `chrF++`, `WER`, and `CER`. It handles language-specific normalization natively (e.g. `urduhack` for Urdu, `indic_nlp` for Hindi). It automatically parses `{src_lang}` and `{tgt_lang}` from your eval manifest and seamlessly plots the resulting curves on WandB as:

`eval/eval_s2t/translate_this_audio_from_src_lang_to_tgt_lang/wer`