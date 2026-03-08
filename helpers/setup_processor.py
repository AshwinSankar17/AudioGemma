import argparse
import os
import sys

# Add src to python path for local imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from transformers import AutoTokenizer, WhisperFeatureExtractor
from processing_audio_gemma import AudioGemmaProcessor

def main():
    parser = argparse.ArgumentParser(description="Create and save AudioGemmaProcessor")
    parser.add_argument("--tokenizer_path", type=str, default="checkpoints/audio-gemma-tokenizer", help="Path to the modified Hugging Face tokenizer")
    parser.add_argument("--audio_model_id", type=str, default="openai/whisper-large-v3", help="Hugging Face model ID for the audio encoder feature extractor")
    parser.add_argument("--output_dir", type=str, default="checkpoints/audio-gemma-processor", help="Output directory to save the processor")
    args = parser.parse_args()

    print(f"Loading modified tokenizer from {args.tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    
    print(f"Loading Whisper feature extractor from {args.audio_model_id}...")
    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.audio_model_id)
    
    print("Initializing AudioGemmaProcessor...")
    processor = AudioGemmaProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    
    print(f"Saving processor to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    processor.save_pretrained(args.output_dir)
    
    print("Done!")

if __name__ == "__main__":
    main()