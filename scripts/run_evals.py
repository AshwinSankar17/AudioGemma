import argparse
import base64
import json
import os
import sys
import string
import re
import torch
import torchaudio
import wandb
from tqdm import tqdm

# Standard metrics
import evaluate # HF evaluate
import sacrebleu
import jiwer

# Normalization libraries
import urduhack
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

# Add src to python path for model imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from modeling_audio_gemma import AudioGemmaForConditionalGeneration
from processing_audio_gemma import AudioGemmaProcessor
from transformers import AutoTokenizer, WhisperFeatureExtractor

def normalize_text(text, language):
    """Applies language-specific text normalization."""
    if not text:
        return ""
        
    text = str(text).strip()
    
    if language == "ur":
        # Urdu normalization
        text = urduhack.normalization.normalize(text)
    elif language in ["hi", "mr", "bn", "gu", "ta", "te", "kn", "ml", "pa", "or"]:
        # Indic normalization
        factory = IndicNormalizerFactory()
        normalizer = factory.get_normalizer(language)
        text = normalizer.normalize(text)
    elif language == "en":
        # Standard English ASR normalization (lowercase, remove basic punctuation)
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        
    return text

def main():
    parser = argparse.ArgumentParser(description="Standalone Evaluation Script for AudioGemma")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model checkpoint")
    parser.add_argument("--eval_manifest", type=str, required=True, help="Path to the NeMo evaluation manifest (JSONL)")
    parser.add_argument("--output_file", type=str, default="eval_results.json", help="Path to save evaluation metrics")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for generation")
    parser.add_argument("--max_new_tokens", type=int, default=256, help="Max new tokens for generation")
    parser.add_argument("--b64_template", type=str, required=True, help="Base64 encoded template string for prompt")
    
    # Wandb arguments
    parser.add_argument("--wandb_run_id", type=str, default="none", help="Wandb run ID to resume/log into")
    parser.add_argument("--wandb_project", type=str, default="none", help="Wandb project name")
    parser.add_argument("--global_step", type=int, default=0, help="Training step associated with this evaluation")
    args = parser.parse_args()

    # Decode the prompt template
    prompt_template = base64.b64decode(args.b64_template).decode('utf-8')
    print(f"Decoded Prompt Template: {prompt_template!r}")

    # Load dataset
    print(f"Loading evaluation dataset from {args.eval_manifest}...")
    dataset = []
    with open(args.eval_manifest, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            dataset.append(data)
            
    if not dataset:
        print("Dataset is empty. Exiting.")
        sys.exit(0)

    # Robustness Check: Ensure the required keys are present in the dataset
    # Extract keys like {src_lang} from the template
    required_keys = [fname for _, fname, _, _ in string.Formatter().parse(prompt_template) if fname]
    
    # Check the first row to see if keys exist
    first_row = dataset[0]
    missing_keys = [key for key in required_keys if key not in first_row]
    
    if missing_keys:
        print(f"WARNING: The following required keys are missing from the manifest: {missing_keys}")
        print("Skipping evaluation for this prompt template to avoid formatting errors.")
        sys.exit(0)

    # Initialize WandB if provided
    if args.wandb_run_id != "none" and args.wandb_project != "none":
        wandb.init(id=args.wandb_run_id, project=args.wandb_project, resume="must")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print(f"Loading model and processor from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model_path) if os.path.exists(os.path.join(args.model_path, "preprocessor_config.json")) else WhisperFeatureExtractor()
    processor = AudioGemmaProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    
    model = AudioGemmaForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    ).to(device)
    model.eval()

    predictions = []
    references = []
    sample_langs = [] # List of tuples (src_lang, tgt_lang)

    print("Starting generation...")
    for i in tqdm(range(0, len(dataset), args.batch_size)):
        batch_items = dataset[i:i + args.batch_size]
        
        audio_tensors = []
        texts = []
        refs = []
        src_langs = []
        tgt_langs = []
        
        for item in batch_items:
            # Load and resample audio
            waveform, sr = torchaudio.load(item["audio_filepath"])
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                waveform = resampler(waveform)
            audio_tensors.append(waveform.squeeze().numpy())
            
            # Extract languages safely (already checked existence above)
            src_lang = item.get("src_lang", "")
            tgt_lang = item.get("tgt_lang", "en") # Fallback to en if not present
            src_langs.append(src_lang)
            tgt_langs.append(tgt_lang)
            
            # Format the prompt text using template dynamically from the row item dictionary
            # Only pass keys that actually exist in the item to avoid KeyError
            format_kwargs = {k: item[k] for k in required_keys if k in item}
            formatted_prompt = prompt_template.format(**format_kwargs)
            
            # Split the formatted prompt by <audio> to construct the content list
            parts = formatted_prompt.split("<audio>")
            content = []
            for idx, part in enumerate(parts):
                if part:
                    content.append({"type": "text", "text": part})
                if idx < len(parts) - 1:
                    content.append({"type": "audio"})
            
            # Use the chat template for the prompt
            messages = [{'role': 'user', 'content': content}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            texts.append(prompt)
            
            # Ground truth
            # We check tgt_text or text, since standard ASR is text and MT could be tgt_text
            refs.append(item.get("tgt_text", item.get("text", "")))

        # Process inputs
        inputs = processor(text=texts, audio=audio_tensors, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
            
        # Extract only the generated part (ignoring the prompt)
        input_lengths = inputs["input_ids"].shape[1]
        generated_ids = generated_ids[:, input_lengths:]
        
        # Decode
        decoded_preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        
        # Normalize
        for pred, ref, s_lang, t_lang in zip(decoded_preds, refs, src_langs, tgt_langs):
            norm_pred = normalize_text(pred, t_lang)
            norm_ref = normalize_text(ref, t_lang)
            predictions.append(norm_pred)
            references.append(norm_ref)
            sample_langs.append((s_lang, t_lang))

    # Compute Metrics Grouped by Language Pairs
    print("Computing metrics by language group...")
    
    from collections import defaultdict
    grouped_data = defaultdict(lambda: {"preds": [], "refs": []})
    
    for p, r, (s_lang, t_lang) in zip(predictions, references, sample_langs):
        # If ASR (src == tgt or src is empty), group by tgt_lang. 
        # If AST (src != tgt and src is not empty), group by {src}_{tgt}.
        if not s_lang or s_lang == t_lang:
            group_key = t_lang if t_lang else "en"
        else:
            group_key = f"{s_lang}_{t_lang}"
            
        grouped_data[group_key]["preds"].append(p)
        grouped_data[group_key]["refs"].append(r)

    metrics = {"num_samples": len(predictions)}
    
    for group_key, data in grouped_data.items():
        g_preds = data["preds"]
        g_refs = data["refs"]
        
        # BLEU & chrF++ (sacrebleu)
        bleu = sacrebleu.corpus_bleu(g_preds, [g_refs])
        chrf = sacrebleu.corpus_chrf(g_preds, [g_refs])
        
        # WER & CER (jiwer)
        valid_preds = []
        valid_refs = []
        for p, r in zip(g_preds, g_refs):
            if r.strip():
                valid_preds.append(p if p.strip() else "<empty>")
                valid_refs.append(r)
                
        if valid_refs:
            wer = jiwer.wer(valid_refs, valid_preds)
            cer = jiwer.cer(valid_refs, valid_preds)
        else:
            wer = 0.0
            cer = 0.0
            
        metrics[f"{group_key}_bleu"] = bleu.score
        metrics[f"{group_key}_chrf"] = chrf.score
        metrics[f"{group_key}_wer"] = wer
        metrics[f"{group_key}_cer"] = cer
        metrics[f"{group_key}_num_samples"] = len(g_preds)

    print("\n--- Evaluation Results ---")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")
            
    # Save to file
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)
    print(f"\nMetrics saved to {args.output_file}")
    
    # Log to WandB
    if wandb.run is not None:
        manifest_name = os.path.splitext(os.path.basename(args.eval_manifest))[0]
        
        log_dict = {}
        for group_key in grouped_data.keys():
            # For logging: eval/{ds_stem}/{group_key}/{metric}
            prefix = f"eval/{manifest_name}/{group_key}"
            log_dict[f"{prefix}/bleu"] = metrics[f"{group_key}_bleu"]
            log_dict[f"{prefix}/chrf"] = metrics[f"{group_key}_chrf"]
            log_dict[f"{prefix}/wer"] = metrics[f"{group_key}_wer"]
            log_dict[f"{prefix}/cer"] = metrics[f"{group_key}_cer"]
                
        wandb.log(log_dict, step=args.global_step)
        print("Metrics successfully logged to WandB.")

if __name__ == "__main__":
    main()