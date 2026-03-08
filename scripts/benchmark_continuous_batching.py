import torch
import torchaudio
import time
import sys
import os

# Add src and inference to sys path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'inference')))

from modeling_audio_gemma import AudioGemmaForConditionalGeneration
from processing_audio_gemma import AudioGemmaProcessor
from transformers import AutoTokenizer, WhisperFeatureExtractor

from inference.cache_manager import KVCachePool
from inference.model_runner import ModelRunner
from inference.scheduler import Scheduler
from inference.continuous_batching import ContinuousBatchingManager

def benchmark_cb():
    model_path = "checkpoints/audio-gemma-base" # Assume this exists for the purpose of the script
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_path)
    processor = AudioGemmaProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    
    model = AudioGemmaForConditionalGeneration.from_pretrained(model_path).to(device)
    
    # Configuration for Continuous Batching
    num_blocks = 1024
    block_size = 16
    num_layers = model.language_model.config.num_hidden_layers
    num_heads = model.language_model.config.num_attention_heads
    head_dim = model.language_model.config.hidden_size // num_heads
    
    print(f"Initializing CB with {num_blocks} blocks of size {block_size}...")
    cache_pool = KVCachePool(num_blocks, block_size, num_layers, num_heads, head_dim, device=device)
    model_runner = ModelRunner(model, processor, cache_pool, device=device)
    
    # Choose scheduler: FIFOScheduler or PrefillFirstScheduler
    from inference.scheduler import FIFOScheduler, PrefillFirstScheduler
    scheduler = PrefillFirstScheduler(cache_pool, max_batch_tokens=2048, max_batch_size=32)
    
    cb_manager = ContinuousBatchingManager(model_runner, scheduler)
    
    # Prepare dummy data
    prompts = ["What is in this audio? <audio>", "Transcribe the following: <audio>"]
    # Create dummy audio tensors [num_mel_bins, 3000]
    dummy_audio = torch.randn(1, 80, 3000)
    audios = [[dummy_audio], [dummy_audio]]
    
    print("Running synchronous batch generation...")
    start_time = time.time()
    results = cb_manager.generate_batch(prompts, audios)
    end_time = time.time()
    
    print(f"Results: {results}")
    print(f"Time taken: {end_time - start_time:.2f}s")

if __name__ == "__main__":
    if os.path.exists("checkpoints/audio-gemma-base"):
        benchmark_cb()
    else:
        print("Model checkpoint not found. This is a skeleton benchmark script.")
