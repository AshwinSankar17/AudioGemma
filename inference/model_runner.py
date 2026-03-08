import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

# Add src and inference to sys path if not already there
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from modeling_audio_gemma import AudioGemmaForConditionalGeneration
from processing_audio_gemma import AudioGemmaProcessor

from .paged_attention import PagedAttention
from .cache_manager import KVCachePool

@dataclass
class Request:
    request_id: str
    prompt: str
    audio_features: Optional[List[torch.Tensor]] # One per <audio> tag
    input_ids: torch.Tensor # Full expanded input IDs
    audio_latents: Optional[List[torch.Tensor]] = None # One per <audio> tag
    
    # State tracking
    num_processed_tokens: int = 0
    generated_tokens: List[int] = None
    is_finished: bool = False
    
    # KVCache mapping
    block_indices: List[int] = None

class ModelRunner:
    def __init__(self, model: AudioGemmaForConditionalGeneration, processor: AudioGemmaProcessor, cache_pool: KVCachePool, device: str = "cuda"):
        self.model = model.to(device).eval()
        self.processor = processor
        self.cache_pool = cache_pool
        self.device = device
        self.audio_token_index = model.audio_token_index
        
        # State used by patched forward
        self.current_block_table = None
        self.current_context_lens = None
        self.layer_idx_counter = 0
        
        # Monkey-patch the language model's attention layers
        self._patch_attention_layers()

    def _patch_attention_layers(self):
        for name, module in self.model.language_model.named_modules():
            # Check for attention module by class name (standard in Gemma/Transformers)
            if "Attention" in module.__class__.__name__:
                module.layer_idx = self.layer_idx_counter
                self.layer_idx_counter += 1
                # Standard override of forward
                module.forward = self._make_paged_attention_forward(module)

    def _make_paged_attention_forward(self, attention_layer):
        def paged_attention_forward(
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            **kwargs
        ):
            # 1. Project Q, K, V
            q = attention_layer.q_proj(hidden_states)
            k = attention_layer.k_proj(hidden_states)
            v = attention_layer.v_proj(hidden_states)
            
            # (Note: In a full implementation, you'd apply RoPE here)
            
            # 2. Reshape for heads
            bsz, q_len, _ = q.shape
            num_heads = attention_layer.num_heads
            head_dim = attention_layer.head_dim
            
            q = q.view(bsz, q_len, num_heads, head_dim).view(-1, num_heads, head_dim)
            k = k.view(bsz, q_len, num_heads, head_dim).view(-1, num_heads, head_dim)
            v = v.view(bsz, q_len, num_heads, head_dim).view(-1, num_heads, head_dim)
            
            # 3. Write to Paged Cache
            key_cache, value_cache = self.cache_pool.get_kv_cache(attention_layer.layer_idx)
            
            PagedAttention.write_to_cache(
                k, v, key_cache, value_cache, 
                self.current_block_table, 
                self.current_context_lens, 
                self.cache_pool.block_size
            )
            
            # 4. Perform PagedAttention
            output = PagedAttention.forward(
                q, key_cache, value_cache, 
                self.current_block_table, 
                self.current_context_lens, 
                self.cache_pool.block_size
            )
            
            # 5. Output projection
            output = output.view(bsz, q_len, -1)
            return attention_layer.o_proj(output), None, None
            
        return paged_attention_forward

    @torch.no_grad()
    def get_audio_latents(self, audio_features: torch.Tensor) -> torch.Tensor:
        return self.model.get_audio_latents(audio_features.to(self.device))

    def prepare_request(self, request_id: str, prompt: str, audio: Optional[Union[torch.Tensor, List[torch.Tensor]]]) -> Request:
        if audio is not None and not isinstance(audio, list):
            audio = [audio]
        inputs = self.processor(text=prompt, audio=audio, return_tensors="pt")
        input_ids = inputs["input_ids"][0]
        audio_latents = []
        if audio is not None:
            for a in audio:
                if a.ndim == 2: a = a.unsqueeze(0)
                latents = self.get_audio_latents(a)
                audio_latents.append(latents.squeeze(0))
        return Request(
            request_id=request_id, prompt=prompt, audio_features=audio,
            input_ids=input_ids, audio_latents=audio_latents,
            generated_tokens=[], block_indices=[]
        )

    @torch.no_grad()
    def prefill_step(
        self, 
        request: Request, 
        chunk_input_ids: torch.Tensor, 
        start_pos: int,
    ) -> torch.Tensor:
        self.current_block_table = torch.tensor([request.block_indices], device=self.device)
        self.current_context_lens = torch.tensor([request.num_processed_tokens], device=self.device)
        
        inputs_embeds = self.model.get_input_embeddings()(chunk_input_ids.to(self.device)).unsqueeze(0)
        is_audio_mask = (chunk_input_ids == self.audio_token_index)
        
        if is_audio_mask.any():
            full_is_audio_mask = (request.input_ids == self.audio_token_index)
            chunk_audio_indices = torch.where(is_audio_mask)[0]
            all_latents = torch.cat(request.audio_latents, dim=0)
            num_audio_before = full_is_audio_mask[:start_pos].sum().item()
            for i, chunk_idx in enumerate(chunk_audio_indices):
                latent_idx = num_audio_before + i
                inputs_embeds[0, chunk_idx] = all_latents[latent_idx].to(inputs_embeds.dtype)

        return self.model.language_model(
            input_ids=None, inputs_embeds=inputs_embeds, use_cache=False
        ).logits

    @torch.no_grad()
    def decode_step(
        self, 
        requests: List[Request], 
    ) -> torch.Tensor:
        if not requests: return None
        
        input_ids = torch.stack([torch.tensor([req.generated_tokens[-1]], device=self.device) for req in requests])
        
        max_blocks = max(len(req.block_indices) for req in requests)
        block_table = [req.block_indices + [0]*(max_blocks - len(req.block_indices)) for req in requests]
        
        self.current_block_table = torch.tensor(block_table, device=self.device)
        self.current_context_lens = torch.tensor([req.num_processed_tokens for req in requests], device=self.device)
        
        return self.model.language_model(
            input_ids=input_ids, use_cache=False
        ).logits
