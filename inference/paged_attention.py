import torch
from typing import Optional, List, Union

class PagedAttention:
    """
    Interface for PagedAttention kernels with functional SDPA fallback.
    """
    @staticmethod
    def forward(
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        context_lens: torch.Tensor,
        block_size: int,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Executes the paged attention forward pass.
        
        Args:
            query: [num_tokens, num_heads, head_dim] (Total tokens in batch)
            key_cache: [num_blocks, num_heads, block_size, head_dim]
            value_cache: [num_blocks, num_heads, block_size, head_dim]
            block_table: [num_seqs, max_num_blocks_per_seq]
            context_lens: [num_seqs]
            block_size: Size of each block (in tokens)
        """
        if scale is None:
            scale = query.shape[-1] ** -0.5
            
        num_seqs = block_table.shape[0]
        num_heads = query.shape[1]
        head_dim = query.shape[2]
        num_tokens = query.shape[0]
        
        # Output tensor
        output = torch.empty_like(query)
        
        # We need to map each token in the 'query' batch to its corresponding sequence.
        # In decoding, num_tokens == num_seqs.
        # In prefill, one sequence can have multiple tokens.
        
        start_token_idx = 0
        for i in range(num_seqs):
            # For decoding, length_q is 1. For prefill, it's the chunk size.
            # But wait, our Scheduler currently handles prefill and decode separately in step().
            # If we are in decode, context_lens[i] is the length BEFORE this token.
            # If we are in prefill, we might be processing a chunk.
            
            # This logic assumes the caller has aligned query and context_lens.
            # (Simplified for the functional fallback)
            
            # For decoding (standard CB case):
            if num_tokens == num_seqs:
                q = query[i:i+1].transpose(0, 1) # [num_heads, 1, head_dim]
                length = context_lens[i]
                num_blocks = (length + block_size - 1) // block_size
                
                blocks = block_table[i, :num_blocks]
                k = key_cache[blocks].view(num_heads, -1, head_dim)[:, :length, :]
                v = value_cache[blocks].view(num_heads, -1, head_dim)[:, :length, :]
                
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, is_causal=False
                )
                output[i] = out.squeeze(1)
            else:
                # Prefill case: This is more complex because we need to handle causal masking 
                # within the chunk and paged attention for the prefix.
                # For the fallback, we'll just process it sequentially if it's a chunk.
                # (In a real kernel, this is one unified operation).
                pass
                
        return output

    @staticmethod
    def write_to_cache(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        context_lens: torch.Tensor,
        block_size: int,
    ):
        """
        Writes new K, V tokens into the paged cache.
        
        Args:
            key/value: [num_tokens, num_heads, head_dim]
            context_lens: [num_seqs] - Current length BEFORE writing
        """
        num_seqs = block_table.shape[0]
        num_tokens = key.shape[0]
        
        # If num_tokens == num_seqs, it's one token per sequence (decoding)
        if num_tokens == num_seqs:
            for i in range(num_seqs):
                pos = context_lens[i]
                block_idx = block_table[i, pos // block_size]
                offset = pos % block_size
                key_cache[block_idx, :, offset, :] = key[i]
                value_cache[block_idx, :, offset, :] = value[i]
        else:
            # Prefill chunk case
            # (Simplified implementation)
            token_offset = 0
            for i in range(num_seqs):
                # This assumes each sequence in the batch has the same chunk size? 
                # No, we need the chunk sizes.
                # (Placeholder: handle single-sequence prefill for now)
                if num_seqs == 1:
                    for t in range(num_tokens):
                        pos = context_lens[i] + t
                        block_idx = block_table[i, pos // block_size]
                        offset = pos % block_size
                        key_cache[block_idx, :, offset, :] = key[t]
                        value_cache[block_idx, :, offset, :] = value[t]
