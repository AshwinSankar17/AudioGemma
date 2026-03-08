import asyncio
import torch
import torch.nn.functional as F
from typing import List, Optional, Union, Dict
from .model_runner import ModelRunner, Request
from .scheduler import Scheduler
from .cache_manager import KVCachePool

class ContinuousBatchingManager:
    """
    Core orchestrator for continuous batching.
    """
    def __init__(self, model_runner: ModelRunner, scheduler: Scheduler):
        self.model_runner = model_runner
        self.scheduler = scheduler
        self.tokenizer = model_runner.processor.tokenizer
        
    def step(self):
        """Perform one iteration of the continuous batching loop."""
        decode_batch, prefill_batch = self.scheduler.schedule()
        
        if not decode_batch and not prefill_batch:
            return
            
        # 1. Prefill (Sequentially for simplicity, or we could batch them)
        for req, start_pos, num_tokens in prefill_batch:
            chunk_ids = req.input_ids[start_pos : start_pos + num_tokens]
            logits = self.model_runner.prefill_step(req, chunk_ids, start_pos)
            
            req.num_processed_tokens += num_tokens
            
            # If entire prompt is processed, generate first token
            if req.num_processed_tokens == len(req.input_ids):
                next_token = torch.argmax(logits[0, -1, :]).item()
                req.generated_tokens.append(next_token)
                if next_token == self.tokenizer.eos_token_id:
                    req.is_finished = True
        
        # 2. Batched Decode
        if decode_batch:
            logits = self.model_runner.decode_step(decode_batch)
            
            # Sample for each request in the batch
            for i, req in enumerate(decode_batch):
                next_token = torch.argmax(logits[i, -1, :]).item()
                req.generated_tokens.append(next_token)
                req.num_processed_tokens += 1
                
                if next_token == self.tokenizer.eos_token_id or len(req.generated_tokens) > 512:
                    req.is_finished = True

        self.scheduler.update_finished_requests()

    def generate_batch(self, prompts: List[str], audios: List[Optional[List[torch.Tensor]]], max_new_tokens: int = 256):
        """Synchronous interface for continuous batching."""
        for i, (p, a) in enumerate(zip(prompts, audios)):
            req = self.model_runner.prepare_request(f"req_{i}", p, a)
            self.scheduler.add_request(req)
            
        results = {}
        while len(results) < len(prompts):
            self.step()
            for req in self.scheduler.finished_requests:
                if req.request_id not in results:
                    results[req.request_id] = self.tokenizer.decode(req.generated_tokens, skip_special_tokens=True)
                    
        return results

class AsyncContinuousBatchingManager:
    """Asynchronous wrapper for ContinuousBatchingManager."""
    def __init__(self, manager: ContinuousBatchingManager):
        self.manager = manager
        self.request_queue = asyncio.Queue()
        self.results = {}
        self._stop_event = asyncio.Event()

    async def add_request(self, prompt: str, audio: Optional[List[torch.Tensor]]) -> str:
        req_id = f"async_req_{id(prompt)}"
        req = self.manager.model_runner.prepare_request(req_id, prompt, audio)
        self.manager.scheduler.add_request(req)
        return req_id

    async def get_result(self, req_id: str):
        while True:
            # Check finished requests in manager
            for req in self.manager.scheduler.finished_requests:
                if req.request_id == req_id:
                    return self.manager.tokenizer.decode(req.generated_tokens, skip_special_tokens=True)
            await asyncio.sleep(0.1)

    async def run_loop(self):
        """Background loop to continuously process requests."""
        while not self._stop_event.is_set():
            self.manager.step()
            await asyncio.sleep(0.01) # Small sleep to yield control
