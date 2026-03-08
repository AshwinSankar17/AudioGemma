import torch
from configuration_audio_gemma import AudioGemmaConfig
from modeling_audio_gemma import AudioGemmaForConditionalGeneration
from processing_audio_gemma import AudioGemmaProcessor
from transformers import WhisperFeatureExtractor, AutoTokenizer, WhisperConfig, Gemma2Config

def test_model_init():
    print("Testing Model Initialization...")
    
    # Tiny configs for testing
    audio_config = WhisperConfig(
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=128,
        d_model=64,
        num_mel_bins=80
    )
    
    text_config = Gemma2Config(
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=128,
        intermediate_size=256,
        vocab_size=1000,
        head_dim=32
    )
    
    config = AudioGemmaConfig(
        audio_config=audio_config,
        text_config=text_config,
        audio_token_index=999,
        downsample_factor=4
    )
    
    model = AudioGemmaForConditionalGeneration(config)
    print("Model initialized successfully.")
    
    # Test forward pass with dummy data
    batch_size = 2
    seq_len = 500
    input_ids = torch.randint(0, 998, (batch_size, seq_len))
    
    # Whisper expects 3000 mel frames.
    # Whisper stride 2 -> 1500.
    # Adapter stride 4 -> 375.
    mel_len = 3000
    num_audio_tokens = 375
    
    # Insert 375 audio tokens in each sequence
    input_ids[:, 10:10+num_audio_tokens] = 999 
    
    audio_features = torch.randn(batch_size, 80, mel_len)
    
    # Forward pass
    outputs = model(
        input_ids=input_ids,
        audio_features=audio_features,
    )
    
    print(f"Forward pass successful. Logits shape: {outputs.logits.shape}")
    assert outputs.logits.shape == (batch_size, seq_len, 1000)
    print("Verification complete.")

if __name__ == "__main__":
    test_model_init()
