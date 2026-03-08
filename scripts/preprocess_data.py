import argparse
import json
import os
import sys
import pandas as pd
from tqdm import tqdm
from datasets import Dataset

# Add src to python path for local imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from transformers import AutoTokenizer, WhisperFeatureExtractor
from processing_audio_gemma import AudioGemmaProcessor

def main():
    parser = argparse.ArgumentParser(description="Preprocess NeMo manifest to Parquet for AudioGemma training")
    parser.add_argument("--manifest_path", type=str, required=True, help="Path to the input NeMo JSONL manifest")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the resulting Parquet files")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the AudioGemma model/tokenizer checkpoints")
    parser.add_argument("--text_column_name", type=str, default="text", help="Column name for the text in manifest")
    parser.add_argument("--audio_filepath_column", type=str, default="audio_filepath", help="Column name for the audio file path in manifest")
    args = parser.parse_args()

    print(f"Loading processor from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model_path) if os.path.exists(os.path.join(args.model_path, "preprocessor_config.json")) else WhisperFeatureExtractor()
    processor = AudioGemmaProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)

    processed_data = []

    print(f"Processing manifest: {args.manifest_path}")
    with open(args.manifest_path, 'r') as f:
        lines = f.readlines()

    for line in tqdm(lines):
        data = json.loads(line)
        text = data.get(args.text_column_name, "")
        audio_path = data.get(args.audio_filepath_column, "")
        
        # Format as standard SFT conversational sequence
        # We assume the user sends audio, and the model outputs the text
        messages = [
            {'role': 'user', 'content': [{'type': 'audio'}]},
            {'role': 'assistant', 'content': text}
        ]
        
        # Apply the Gemma chat template
        full_text = processor.apply_chat_template(messages, tokenize=False)
        
        # To compute labels properly, we must mask the user prompt part.
        # We find the length of the prompt (the user turn)
        prompt_messages = [messages[0]]
        prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        
        # Tokenize the full conversation
        inputs = processor(text=full_text, audio=None)
        input_ids = inputs["input_ids"][0]
        
        # Tokenize the prompt alone to find its length
        prompt_inputs = processor(text=prompt_text, audio=None)
        prompt_ids = prompt_inputs["input_ids"][0]
        prompt_len = len(prompt_ids)
        
        labels = list(input_ids)
        # Mask out the user prompt so loss is only calculated on the assistant response
        for i in range(min(prompt_len, len(labels))):
            labels[i] = -100

        processed_data.append({
            "input_ids": input_ids,
            "labels": labels,
            "length": len(input_ids),
            "audio_filepath": audio_path
        })

    os.makedirs(args.output_dir, exist_ok=True)
    
    # Convert to Hugging Face Dataset and save as Parquet
    dataset = Dataset.from_list(processed_data)
    parquet_path = os.path.join(args.output_dir, "dataset.parquet")
    print(f"Saving {len(dataset)} examples to {parquet_path}...")
    dataset.to_parquet(parquet_path)
    print("Preprocessing complete!")

if __name__ == "__main__":
    main()