import json

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class TokenBudgetBatchSampler(Sampler):
    """
    A Sampler that packs sequences to maximize token budget up to max_seq_len,
    yielding flat lists of indices that the PackingCollator will reconstruct into
    exactly `batch_size` padded sequences.
    """
    def __init__(self, dataset_lengths, max_seq_len, batch_size, drop_last=False, shuffle=True):
        self.dataset_lengths = dataset_lengths
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle

    def __iter__(self):
        indices = list(range(len(self.dataset_lengths)))
        if self.shuffle:
            np.random.shuffle(indices)
            
        current_batch_of_batches = []
        current_pack = []
        current_len = 0
        
        for idx in indices:
            l = self.dataset_lengths[idx]
            if l > self.max_seq_len:
                continue # Skip items longer than max_seq_len
                
            if current_len + l > self.max_seq_len:
                current_batch_of_batches.append(current_pack)
                current_pack = [idx]
                current_len = l
                
                if len(current_batch_of_batches) == self.batch_size:
                    # Yield a flat list; the collator will greedily pack them the same way
                    yield [i for pack in current_batch_of_batches for i in pack]
                    current_batch_of_batches = []
            else:
                current_pack.append(idx)
                current_len += l
                
        if current_pack:
            current_batch_of_batches.append(current_pack)
            
        if current_batch_of_batches and not self.drop_last:
            yield [i for pack in current_batch_of_batches for i in pack]

    def __len__(self):
        # A rough estimate
        total_tokens = sum(self.dataset_lengths)
        packs = total_tokens // self.max_seq_len
        return packs // self.batch_size


class PackingCollator:
    def __init__(self, pad_token_id, max_seq_len):
        self.pad_token_id = pad_token_id
        self.max_seq_len = max_seq_len

    def __call__(self, features):
        """
        features: list of dicts with 'input_ids', 'labels', and optional 'audio_features'
        We greedily pack them up to max_seq_len.
        """
        packed_batch = []
        current_input_ids = []
        current_labels = []
        current_audio_features = []
        current_seq_lengths = []
        
        for feature in features:
            ids = feature["input_ids"]
            lbls = feature["labels"]
            audios = feature.get("audio_features", None)
            
            if len(current_input_ids) + len(ids) > self.max_seq_len:
                packed_batch.append({
                    "input_ids": current_input_ids,
                    "labels": current_labels,
                    "audio_features": current_audio_features,
                    "seq_lengths": current_seq_lengths
                })
                current_input_ids = []
                current_labels = []
                current_audio_features = []
                current_seq_lengths = []
                
            current_input_ids.extend(ids)
            current_labels.extend(lbls)
            if audios is not None:
                # audios shape might be [num_audios_in_item, mel, seq]
                current_audio_features.append(audios)
            current_seq_lengths.append(len(ids))
            
        if current_input_ids:
            packed_batch.append({
                "input_ids": current_input_ids,
                "labels": current_labels,
                "audio_features": current_audio_features,
                "seq_lengths": current_seq_lengths
            })
            
        batch_input_ids = []
        batch_labels = []
        batch_attention_mask = []
        batch_position_ids = []
        batch_audio_features = []
        
        for pack in packed_batch:
            ids = pack["input_ids"]
            lbls = pack["labels"]
            seq_lens = pack["seq_lengths"]
            
            pad_len = self.max_seq_len - len(ids)
            
            batch_input_ids.append(ids + [self.pad_token_id] * pad_len)
            batch_labels.append(lbls + [-100] * pad_len)
            
            # Position IDs resetting at document boundaries
            pos_ids = []
            for slen in seq_lens:
                pos_ids.extend(list(range(slen)))
            pos_ids.extend([0] * pad_len)
            batch_position_ids.append(pos_ids)
            
            # 1D Padding Attention Mask
            mask = [1] * len(ids) + [0] * pad_len
            batch_attention_mask.append(mask)
            
            if pack["audio_features"]:
                batch_audio_features.append(torch.cat(pack["audio_features"], dim=0))
            
        batch = {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "position_ids": torch.tensor(batch_position_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
        }
        
        # Flat batching for all audios across the batch
        if batch_audio_features:
            batch["audio_features"] = torch.cat(batch_audio_features, dim=0)
            
        return batch

def process_nemo_manifest_row(row, processor):
    """
    Parses a single row from a NeMo manifest and applies processor and SFT label masking.
    Example row format: {"prompt": "...", "response": "...", "audio_filepaths": ["path1", "path2"]}
    """
    data = json.loads(row)
    prompt = data.get("prompt", "")
    response = data.get("response", "")
    
    # In SFT, we format prompt + response. We mask prompt tokens.
    # Gemma uses <start_of_turn>user ... <end_of_turn>\n<start_of_turn>model ... <end_of_turn>
    full_text = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n{response}<end_of_turn>"
    prompt_text = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    
    # Load audios if applicable (assuming torchaudio load or similar, omitted for brevity)
    # audio_tensors = [load_audio(path) for path in data.get("audio_filepaths", [])]
    # For now, let's assume the dataset yields the tensors directly or we do it here.
    
    # Tokenize full text
    # The processor will replace <audio> with Audio X: <bos>...<eos>
    inputs = processor(text=full_text, audio=None) # audio would be passed here
    
    # Create SFT labels: clone input_ids, mask prompt
    prompt_inputs = processor(text=prompt_text, audio=None)
    prompt_len = len(prompt_inputs["input_ids"][0])
    
    labels = inputs["input_ids"][0].clone().tolist()
    # Mask out user prompt and audio tokens
    for i in range(prompt_len):
        labels[i] = -100
        
    return {
        "input_ids": inputs["input_ids"][0].tolist(),
        "labels": labels,
        # "audio_features": inputs["audio_features"] # if audio was processed
    }
