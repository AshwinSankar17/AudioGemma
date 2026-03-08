import os
import sys
import subprocess
import shlex
from dataclasses import dataclass, field
from typing import Optional, Any

import numpy as np
import torch
import torchaudio
import wandb
from datasets import load_dataset
from torch.utils.data import DataLoader, Sampler
from transformers import (
    HfArgumentParser, 
    TrainingArguments, 
    Trainer, 
    TrainerCallback,
    TrainerState,
    TrainerControl,
    WhisperFeatureExtractor, 
    AutoTokenizer
)

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from modeling_audio_gemma import AudioGemmaForConditionalGeneration

@dataclass
class ModelArguments:
    model_path: str = field(metadata={"help": "Path to initialized model directory"})
    max_seq_len: int = field(default=2048, metadata={"help": "Maximum sequence length"})

@dataclass
class DataArguments:
    dataset_path: str = field(metadata={"help": "Path to preprocessed parquet directory"})
    eval_dataset_path: Optional[str] = field(default=None, metadata={"help": "Path to evaluation parquet directory"})

@dataclass
class RemoteEvalArguments:
    remote_eval_ip: Optional[str] = field(default=None, metadata={"help": "IP address of the remote evaluation node (e.g. 192.168.1.100). If provided, triggers remote headless evals on checkpoint save."})
    remote_eval_user: Optional[str] = field(default="ubuntu", metadata={"help": "SSH username for remote evaluation node"})
    remote_eval_key: Optional[str] = field(default=None, metadata={"help": "Optional path to SSH private key (-i flag)"})
    remote_workspace_dir: Optional[str] = field(default=None, metadata={"help": "Absolute path to the workspace on the shared network drive (e.g. /mnt/shared/audio_gemma)"})
    remote_env_cmd: str = field(default="source .venv/bin/activate", metadata={"help": "Command to activate environment on the remote node"})
    remote_eval_manifest: Optional[str] = field(default=None, metadata={"help": "NeMo manifest to evaluate against on the remote node"})
    remote_eval_prompt_template: str = field(default="Transcribe this audio.\\n<audio>", metadata={"help": "Prompt template string for the remote eval script"})

class RemoteEvalCallback(TrainerCallback):
    """
    A callback that asynchronously dispatches an evaluation job to a remote node
    every time a checkpoint is saved.
    """
    def __init__(self, remote_args: RemoteEvalArguments):
        self.args = remote_args

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        # We only want to trigger this from the main process
        if not state.is_world_process_zero:
            return

        if not self.args.remote_eval_ip or not self.args.remote_workspace_dir or not self.args.remote_eval_manifest:
            print("Remote evaluation skipped. Missing IP, workspace_dir, or eval_manifest in config.")
            return

        # Get the latest checkpoint folder
        checkpoint_folder = f"checkpoint-{state.global_step}"
        checkpoint_path = os.path.join(args.output_dir, checkpoint_folder)
        
        # Ensure path is absolute for the shared drive
        absolute_checkpoint_path = os.path.abspath(checkpoint_path)

        # Get current wandb run info to pass to the eval script
        wandb_run_id = wandb.run.id if wandb.run else "none"
        wandb_project = wandb.run.project if wandb.run else "none"

        # Build the SSH command
        ssh_base = ["ssh"]
        if self.args.remote_eval_key:
            ssh_base.extend(["-i", self.args.remote_eval_key])
        
        target = f"{self.args.remote_eval_user}@{self.args.remote_eval_ip}"
        ssh_base.append(target)

        # The remote bash script we just created
        launcher_script = os.path.join(self.args.remote_workspace_dir, "scripts", "remote_eval_launcher.sh")
        
        remote_cmd = (
            f"bash {shlex.quote(launcher_script)} "
            f"{shlex.quote(self.args.remote_workspace_dir)} "
            f"{shlex.quote(self.args.remote_env_cmd)} "
            f"{shlex.quote(absolute_checkpoint_path)} "
            f"{shlex.quote(self.args.remote_eval_manifest)} "
            f"{shlex.quote(self.args.remote_eval_prompt_template)} "
            f"eval_results.json "
            f"{shlex.quote(wandb_run_id)} "
            f"{shlex.quote(wandb_project)}"
        )

        ssh_base.append(remote_cmd)

        print(f"\n[RemoteEvalCallback] Dispatching evaluation for {checkpoint_folder} to {target}...")
        try:
            # Popen is non-blocking. The SSH command executes, appends to the queue, and immediately exits.
            subprocess.Popen(ssh_base, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"[RemoteEvalCallback] Failed to dispatch remote eval: {e}")

class SequencePackingSampler(Sampler):
    def __init__(
        self,
        dataset,
        max_seq_len: int,
        shuffle: bool = True,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.max_seq_len = max_seq_len
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size

        if "length" not in dataset.column_names:
            print("WARNING: 'length' column not found. Precompute it during preprocessing for speed!")
            dataset = dataset.map(lambda x: {"length": len(x["input_ids"])}, num_proc=os.cpu_count())
            
        self.lengths = np.array(dataset["length"], dtype=np.int32)
        self.bins = self._pack()

    def _pack(self) -> list[list[int]]:
        rng = np.random.default_rng(self.seed)
        indices = rng.permutation(len(self.lengths)) if self.shuffle else np.arange(len(self.lengths))

        bins: list[list[int]] = []
        current_bin: list[int] = []
        current_len = 0

        for idx in indices:
            seq_len = int(self.lengths[idx])
            if seq_len > self.max_seq_len:
                # Oversized sample: its own bin, collator will truncate
                bins.append([int(idx)])
                continue
            if current_len + seq_len > self.max_seq_len:
                if current_bin:
                    bins.append(current_bin)
                current_bin = [int(idx)]
                current_len = seq_len
            else:
                current_bin.append(int(idx))
                current_len += seq_len

        if current_bin:
            bins.append(current_bin)

        # Shard bins across FSDP ranks
        total = (len(bins) // self.world_size) * self.world_size
        bins = bins[:total]
        bins = bins[self.rank :: self.world_size]

        return bins

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(self.bins)) if self.shuffle else np.arange(len(self.bins))
        for i in order:
            yield self.bins[i]

    def __len__(self):
        return len(self.bins)


class ParquetDataset(torch.utils.data.Dataset):
    def __init__(self, hf_dataset, feature_extractor):
        self.dataset = hf_dataset
        self.feature_extractor = feature_extractor
        self.column_names = self.dataset.column_names

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        audio_path = item["audio_filepath"]
        
        waveform, sr = torchaudio.load(audio_path)
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)
            
        waveform = waveform.squeeze().numpy()
        audio_features = self.feature_extractor(waveform, sampling_rate=16000, return_tensors="pt").input_features[0]
        
        return {
            "input_ids": item["input_ids"],
            "labels": item["labels"],
            "audio_features": audio_features
        }

@dataclass
class PackingCollator:
    max_seq_len: int
    pad_token_id: int

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_ids_parts = []
        labels_parts = []
        position_ids_parts = []
        audio_features_parts = []

        for sample in samples:
            ids = sample["input_ids"][: self.max_seq_len]
            lbls = sample["labels"][: self.max_seq_len]
            seq_len = len(ids)

            input_ids_parts.append(ids)
            labels_parts.append(lbls)
            position_ids_parts.append(list(range(seq_len)))
            audio_features_parts.append(sample["audio_features"])

        flat_input_ids    = sum(input_ids_parts, [])
        flat_labels       = sum(labels_parts, [])
        flat_position_ids = sum(position_ids_parts, [])

        packed_len = len(flat_input_ids)
        pad_len = self.max_seq_len - packed_len

        flat_input_ids    = flat_input_ids    + [self.pad_token_id] * pad_len
        flat_labels       = flat_labels       + [-100] * pad_len
        flat_position_ids = flat_position_ids + [0] * pad_len
        attention_mask    = [1] * packed_len  + [0] * pad_len

        return {
            "input_ids":      torch.tensor([flat_input_ids],    dtype=torch.long),
            "labels":         torch.tensor([flat_labels],       dtype=torch.long),
            "attention_mask": torch.tensor([attention_mask],    dtype=torch.long),
            "position_ids":   torch.tensor([flat_position_ids], dtype=torch.long),
            # Model expects [total_audios, mel_bins, seq_len], so we stack across the pack
            "audio_features": torch.stack(audio_features_parts, dim=0),
        }


class PackingTrainer(Trainer):
    def __init__(self, *args, max_seq_len: int, pad_token_id: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id

    def get_train_dataloader(self):
        sampler = SequencePackingSampler(
            dataset=self.train_dataset.dataset, # Need the underlying HF dataset for lengths
            max_seq_len=self.max_seq_len,
            shuffle=True,
            seed=self.args.seed,
            rank=self.args.process_index,
            world_size=self.args.world_size,
        )

        return DataLoader(
            self.train_dataset,
            batch_sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments, RemoteEvalArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args, remote_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args, remote_args = parser.parse_args_into_dataclasses()
        
    print(f"Loading model from {model_args.model_path}...")
    model = AudioGemmaForConditionalGeneration.from_pretrained(model_args.model_path)
    
    # Freeze the LLM entirely, only train the adapter and (optionally) Whisper
    # Typical multi-modal training freezes LLM and Vision/Audio encoder
    print("Freezing LLM weights...")
    for param in model.language_model.parameters():
        param.requires_grad = False
        
    print("Freezing Whisper encoder weights...")
    for param in model.audio_encoder.parameters():
        param.requires_grad = False

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_path)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_args.model_path) if os.path.exists(os.path.join(model_args.model_path, "preprocessor_config.json")) else WhisperFeatureExtractor()
    
    print(f"Loading train dataset from {data_args.dataset_path}...")
    train_data_files = [os.path.join(p, "*.parquet") for p in data_args.dataset_path.split("+")]
    hf_train_dataset = load_dataset("parquet", data_files=train_data_files)["train"]
    train_dataset = ParquetDataset(hf_train_dataset, feature_extractor)
    
    eval_dataset = None
    if data_args.eval_dataset_path:
        print(f"Loading eval dataset from {data_args.eval_dataset_path}...")
        eval_data_files = [os.path.join(p, "*.parquet") for p in data_args.eval_dataset_path.split("+")]
        hf_eval_dataset = load_dataset("parquet", data_files=eval_data_files)["train"]
        eval_dataset = ParquetDataset(hf_eval_dataset, feature_extractor)
    
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    collator = PackingCollator(max_seq_len=model_args.max_seq_len, pad_token_id=pad_token_id)
    
    # Force batch size to 1 since we're using batch_sampler
    training_args.per_device_train_batch_size = 1
    
    callbacks = []
    if remote_args.remote_eval_ip:
        callbacks.append(RemoteEvalCallback(remote_args))
        
    trainer = PackingTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        max_seq_len=model_args.max_seq_len,
        pad_token_id=pad_token_id,
        callbacks=callbacks
    )
    
    print("Starting training...")
    trainer.train()

if __name__ == "__main__":
    main()