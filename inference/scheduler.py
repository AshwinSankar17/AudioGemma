from collections import deque
from typing import List, Optional, Tuple
from .model_runner import Request
from .cache_manager import KVCachePool

class Scheduler:
    """
    Base Scheduler with memory budgeting.
    """
    def __init__(
        self,
        cache_pool: KVCachePool,
        max_batch_tokens: int,
        max_batch_size: int,
    ):
        self.cache_pool = cache_pool
        self.max_batch_tokens = max_batch_tokens
        self.max_batch_size = max_batch_size
        
        self.waiting_queue = deque()
        self.running_requests = []
        self.finished_requests = []

    def add_request(self, request: Request):
        self.waiting_queue.append(request)

    def schedule(self) -> Tuple[List[Request], List[Tuple[Request, int, int]]]:
        raise NotImplementedError

    def update_finished_requests(self):
        new_running = []
        for req in self.running_requests:
            if req.is_finished:
                self.finished_requests.append(req)
                # Free memory
                self.cache_pool.free_blocks_by_indices(req.block_indices)
            else:
                new_running.append(req)
        self.running_requests = new_running

class FIFOScheduler(Scheduler):
    """
    Prioritizes decoding for ongoing requests to minimize latency.
    """
    def schedule(self) -> Tuple[List[Request], List[Tuple[Request, int, int]]]:
        decode_batch = []
        prefill_batch = []
        
        current_tokens = 0
        current_batch_size = 0
        
        # 1. Prioritize ongoing decode requests
        for req in self.running_requests:
            if req.num_processed_tokens < len(req.input_ids):
                continue # This is a prefill request that was partially processed
                
            if current_tokens + 1 > self.max_batch_tokens or current_batch_size + 1 > self.max_batch_size:
                break
            
            # Allocate a new block if needed
            if (req.num_processed_tokens % self.cache_pool.block_size) == 0:
                new_blocks = self.cache_pool.allocate_blocks(1)
                if new_blocks is None:
                    break
                req.block_indices.extend(new_blocks)
                
            decode_batch.append(req)
            current_tokens += 1
            current_batch_size += 1

        # 2. Schedule prefill requests (new or partial)
        while self.waiting_queue and current_tokens < self.max_batch_tokens and current_batch_size < self.max_batch_size:
            req = self.waiting_queue[0]
            remaining = len(req.input_ids) - req.num_processed_tokens
            available = self.max_batch_tokens - current_tokens
            num_to_process = min(remaining, available)
            
            if num_to_process <= 0:
                break
                
            # Memory check
            num_blocks_needed = (req.num_processed_tokens + num_to_process + self.cache_pool.block_size - 1) // self.cache_pool.block_size
            current_blocks = len(req.block_indices) if req.block_indices else 0
            
            if num_blocks_needed > current_blocks:
                new_blocks = self.cache_pool.allocate_blocks(num_blocks_needed - current_blocks)
                if new_blocks is None:
                    break
                if req.block_indices is None: req.block_indices = []
                req.block_indices.extend(new_blocks)
            
            prefill_batch.append((req, req.num_processed_tokens, num_to_process))
            current_tokens += num_to_process
            current_batch_size += 1
            
            if req not in self.running_requests:
                self.running_requests.append(req)
                
            if req.num_processed_tokens + num_to_process == len(req.input_ids):
                self.waiting_queue.popleft()
            else:
                break # Limit to one partial prefill per step
                
        return decode_batch, prefill_batch

class PrefillFirstScheduler(Scheduler):
    """
    Prioritizes new requests to minimize Time to First Token (TTFT).
    """
    def schedule(self) -> Tuple[List[Request], List[Tuple[Request, int, int]]]:
        decode_batch = []
        prefill_batch = []
        
        current_tokens = 0
        current_batch_size = 0
        
        # 1. Prioritize new requests (Prefill)
        while self.waiting_queue and current_tokens < self.max_batch_tokens and current_batch_size < self.max_batch_size:
            req = self.waiting_queue[0]
            remaining = len(req.input_ids) - req.num_processed_tokens
            available = self.max_batch_tokens - current_tokens
            num_to_process = min(remaining, available)
            
            if num_to_process <= 0:
                break
                
            num_blocks_needed = (req.num_processed_tokens + num_to_process + self.cache_pool.block_size - 1) // self.cache_pool.block_size
            current_blocks = len(req.block_indices) if req.block_indices else 0
            
            if num_blocks_needed > current_blocks:
                new_blocks = self.cache_pool.allocate_blocks(num_blocks_needed - current_blocks)
                if new_blocks is None:
                    break
                if req.block_indices is None: req.block_indices = []
                req.block_indices.extend(new_blocks)
            
            prefill_batch.append((req, req.num_processed_tokens, num_to_process))
            current_tokens += num_to_process
            current_batch_size += 1
            
            if req not in self.running_requests:
                self.running_requests.append(req)
                
            if req.num_processed_tokens + num_to_process == len(req.input_ids):
                self.waiting_queue.popleft()
            else:
                break 

        # 2. Schedule ongoing decode requests
        for req in self.running_requests:
            if req.num_processed_tokens < len(req.input_ids):
                continue
                
            if current_tokens + 1 > self.max_batch_tokens or current_batch_size + 1 > self.max_batch_size:
                break
            
            if (req.num_processed_tokens % self.cache_pool.block_size) == 0:
                new_blocks = self.cache_pool.allocate_blocks(1)
                if new_blocks is None:
                    break
                req.block_indices.extend(new_blocks)
                
            decode_batch.append(req)
            current_tokens += 1
            current_batch_size += 1

        return decode_batch, prefill_batch
