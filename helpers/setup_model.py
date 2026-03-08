import argparse
import os
import sys

# Add src to python path for local imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from configuration_audio_gemma import AudioGemmaConfig
from modeling_audio_gemma import AudioGemmaForConditionalGeneration
from processing_audio_gemma import AudioGemmaProcessor
from transformers import AutoConfig, AutoModelForCausalLM, WhisperModel


def main():
    parser = argparse.ArgumentParser(description="Compose and setup AudioGemma model")
    parser.add_argument("--llm_model_id", type=str, default="google/gemma-3-1b-pt", help="Hugging Face model ID for the LLM")
    parser.add_argument("--audio_model_id", type=str, default="openai/whisper-large-v3", help="Hugging Face model ID for the audio encoder")
    parser.add_argument("--processor_path", type=str, default="checkpoints/audio-gemma-processor", help="Path to custom AudioGemmaProcessor")
    parser.add_argument("--output_dir", type=str, default="checkpoints/audio-gemma-base", help="Output directory to save the composed model")
    args = parser.parse_args()

    print(f"Loading processor from {args.processor_path}...")
    processor = AudioGemmaProcessor.from_pretrained(args.processor_path)
    tokenizer = processor.tokenizer

    # Retrieve IDs from the tokenizer
    audio_bos_id = tokenizer.convert_tokens_to_ids("<audio_bos>")
    audio_token_id = tokenizer.convert_tokens_to_ids("<audio>")
    audio_eos_id = tokenizer.convert_tokens_to_ids("<audio_eos>")
    
    if None in [audio_bos_id, audio_token_id, audio_eos_id] or tokenizer.unk_token_id in [audio_bos_id, audio_token_id, audio_eos_id]:
        raise ValueError("Audio tokens not found in the tokenizer. Did you run extend_tokenizer.py?")
        
    print(f"Token IDs: <audio_bos>={audio_bos_id}, <audio>={audio_token_id}, <audio_eos>={audio_eos_id}")

    print(f"Loading base configs...")
    text_config = AutoConfig.from_pretrained(args.llm_model_id)
    audio_config = AutoConfig.from_pretrained(args.audio_model_id)

    print("Composing AudioGemmaConfig...")
    config = AudioGemmaConfig(
        text_config=text_config.to_dict(),
        audio_config=audio_config.to_dict(),
        audio_token_index=audio_token_id,
        audio_bos_token_index=audio_bos_id,
        audio_eos_token_index=audio_eos_id,
        downsample_factor=4
    )
    
    # Ensure text_config vocab size is aligned with tokenizer
    if len(tokenizer) > config.text_config.vocab_size:
        config.text_config.vocab_size = len(tokenizer)

    print("Initializing AudioGemmaForConditionalGeneration...")
    model = AudioGemmaForConditionalGeneration(config)

    print(f"Loading pretrained weights from {args.llm_model_id}...")
    llm = AutoModelForCausalLM.from_pretrained(args.llm_model_id)
    model.language_model.load_state_dict(llm.state_dict(), strict=False)
    
    if len(tokenizer) > text_config.vocab_size:
        print(f"Resizing language model token embeddings to {len(tokenizer)}")
        model.language_model.resize_token_embeddings(len(tokenizer))
        
    del llm

    print(f"Loading pretrained weights from {args.audio_model_id}...")
    whisper = WhisperModel.from_pretrained(args.audio_model_id).encoder
    model.audio_encoder.load_state_dict(whisper.state_dict())
    del whisper

    print(f"Saving composed model and processor to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print("Done!")

if __name__ == "__main__":
    main()