import argparse
import os

import sentencepiece.sentencepiece_model_pb2 as sp_pb2_model
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Extend Gemma Tokenizer using SentencePiece")
    parser.add_argument("--llm_model_id", type=str, default="google/gemma-3-1b-pt", help="Hugging Face model ID for the LLM")
    parser.add_argument("--output_dir", type=str, default="checkpoints/audio-gemma-tokenizer", help="Output directory to save the modified tokenizer")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Downloading tokenizer.model from {args.llm_model_id}...")
    try:
        model_path = hf_hub_download(repo_id=args.llm_model_id, filename="tokenizer.model")
    except Exception as e:
        print(f"Failed to download tokenizer.model: {e}")
        print("Ensure you are logged into huggingface (huggingface-cli login) and have access to the model.")
        return
        
    m = sp_pb2_model.ModelProto()
    with open(model_path, "rb") as f:
        m.ParseFromString(f.read())
    
    audio_tokens = ["<audio_bos>", "<audio>", "<audio_eos>"]
    replaced = 0
    
    print("Modifying SentencePiece ModelProto...")
    for piece in m.pieces:
        if piece.piece.startswith("<reserved_") or piece.piece.startswith("<unused"):
            if replaced < len(audio_tokens):
                old_token = piece.piece
                piece.piece = audio_tokens[replaced]
                print(f"Replaced {old_token} -> {piece.piece}")
                replaced += 1
            if replaced == len(audio_tokens):
                break
                
    if replaced < len(audio_tokens):
        print(f"Warning: Only replaced {replaced}/{len(audio_tokens)} tokens.")
        
    modified_model_path = os.path.join(args.output_dir, "tokenizer.model")
    with open(modified_model_path, "wb") as f:
        f.write(m.SerializeToString())
        
    print(f"Saved modified sentencepiece model to {modified_model_path}")
    
    print("Converting back to HuggingFace tokenizer format...")
    # Load tokenizer from the original config but point it to the modified local file
    # This natively regenerates the tokenizer.json fast tokenizer formats for HF
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model_id, vocab_file=modified_model_path)
    
    tokenizer.save_pretrained(args.output_dir)
    print(f"Successfully saved HuggingFace Tokenizer to {args.output_dir}")

if __name__ == "__main__":
    main()