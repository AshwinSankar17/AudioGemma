import torch
from typing import List, Tuple, Optional

class KVCachePool:
    """
    Manages a large pre-allocated GPU tensor to serve as a global paged KV cache.
    """
    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda"
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        
        # Pre-allocate cache tensor: [num_layers, 2, num_blocks, num_heads, block_size, head_dim]
        # The 2 is for Key and Value.
        self.cache = torch.empty(
            (num_layers, 2, num_blocks, num_heads, block_size, head_dim),
            dtype=dtype,
            device=device
        )
        
        # Free blocks list
        self.free_blocks = list(range(num_blocks))
        # Maps request_id to list of block_indices
        self.block_table = {}

    def allocate_blocks(self, num_required: int) -> Optional[List[int]]:
        if len(self.free_blocks) < num_required:
            return None
        
        allocated = self.free_blocks[:num_required]
        self.free_blocks = self.free_blocks[num_required:]
        return allocated

    def free_blocks_by_indices(self, indices: List[int]):
        self.free_blocks.extend(indices)
        # Keep it sorted to avoid fragmentation issues if needed (optional)
        self.free_blocks.sort()

    def get_num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def get_kv_cache(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns the Key and Value cache tensors for a specific layer."""
        return self.cache[layer_idx, 0], self.cache[layer_idx, 1]
