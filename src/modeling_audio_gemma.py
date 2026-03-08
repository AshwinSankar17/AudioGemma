from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    PreTrainedModel,
)
from transformers.activations import ACT2FN
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm
from transformers.models.whisper.modeling_whisper import WhisperEncoder
from transformers.utils import torch_compilable_check

from configuration_audio_gemma import AudioGemmaConfig


class AudioGemmaModalityAdapter(nn.Module):
    def __init__(self, config: AudioGemmaConfig):
        super().__init__()
        self.downsample_factor = config.downsample_factor
        
        audio_hidden_size = config.audio_config.d_model
        text_hidden_size = config.text_config.hidden_size
        
        # Conv1d for temporal downsampling
        # input shape: [total_audios, hidden, seq]
        self.conv = nn.Conv1d(
            in_channels=audio_hidden_size,
            out_channels=audio_hidden_size,
            kernel_size=self.downsample_factor,
            stride=self.downsample_factor,
            padding=0,
        )
        
        eps = getattr(config.text_config, "rms_norm_eps", 1e-6)
        self.input_norm = Gemma3RMSNorm(audio_hidden_size, eps=eps)
        
        intermediate_size = getattr(config.text_config, "intermediate_size", text_hidden_size * 4)
        
        # SwiGLU MLP
        self.gate_proj = nn.Linear(audio_hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(audio_hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, text_hidden_size, bias=False)
        hidden_act = getattr(config.text_config, "hidden_act", "gelu_pytorch_tanh")
        self.act_fn = ACT2FN[hidden_act]
        
        self.output_norm = Gemma3RMSNorm(text_hidden_size, eps=eps)
        
    def forward(self, audio_features: torch.FloatTensor):
        # audio_features: [total_audios, seq, hidden]
        # Transpose for Conv1d: [total_audios, hidden, seq]
        x = audio_features.transpose(1, 2)
        x = self.conv(x)
        # Transpose back: [total_audios, seq_downsampled, hidden]
        x = x.transpose(1, 2)
        
        x = self.input_norm(x)
        
        # SwiGLU
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        x = self.down_proj(gate * up)
        
        x = self.output_norm(x)
        return x


class AudioGemmaPreTrainedModel(PreTrainedModel):
    config_class = AudioGemmaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["WhisperEncoderLayer", "Gemma3DecoderLayer"]

    def _init_weights(self, module):
        std = getattr(self.config, "initializer_range", 0.02)
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class AudioGemmaForConditionalGeneration(AudioGemmaPreTrainedModel, GenerationMixin):
    def __init__(self, config: AudioGemmaConfig):
        super().__init__(config)
        self.audio_encoder = WhisperEncoder(config.audio_config)
        self.multi_modal_projector = AudioGemmaModalityAdapter(config)
        
        # Initialize the LLM from config
        self.language_model = AutoModelForCausalLM.from_config(config.text_config)
        
        self.audio_token_index = config.audio_token_index
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.language_model.set_output_embeddings(new_embeddings)

    def _get_audio_output_lengths(self, input_lengths):
        """
        Computes the sequence length after Whisper encoder and our Modality Adapter.
        """
        # Whisper Conv1
        lengths = (input_lengths - 1) // 2 + 1
        # Whisper Conv2
        lengths = (lengths - 1) // 2 + 1
        # Modality Adapter Conv1d (padding=0, stride=downsample_factor, kernel_size=downsample_factor)
        factor = self.config.downsample_factor
        lengths = (lengths - factor) // factor + 1
        return lengths

    def get_audio_latents(self, audio_features: torch.FloatTensor) -> torch.FloatTensor:
        """Helper to extract audio latents explicitly for caching."""
        audio_outputs = self.audio_encoder(audio_features)
        audio_hidden_states = audio_outputs.last_hidden_state
        return self.multi_modal_projector(audio_hidden_states)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        audio_features=None,
        audio_attention_mask=None,
        **kwargs,
    ):
        past_length = 0
        if past_key_values is not None:
            if hasattr(past_key_values, "get_seq_length"):
                past_length = past_key_values.get_seq_length()
            else:
                past_length = past_key_values[0][0].shape[-2]
                
        # If past_length > 0, we are in the generation phase
        if past_length > 0:
            input_ids = input_ids[:, past_length:]
            # We don't need audio_features anymore because they're in the KV cache
            audio_features = None
            audio_attention_mask = None

        model_inputs = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "attention_mask": attention_mask,
            "audio_features": audio_features,
            "audio_attention_mask": audio_attention_mask,
        }
        
        # Also need to handle inputs_embeds for standard generation 
        if inputs_embeds is not None and past_length == 0:
            model_inputs["inputs_embeds"] = inputs_embeds
            
        # Add flash-attention standard kwargs
        if "position_ids" in kwargs:
            model_inputs["position_ids"] = kwargs["position_ids"]
        if "cu_seq_lens" in kwargs:
            model_inputs["cu_seq_lens"] = kwargs["cu_seq_lens"]
        if "max_seqlen" in kwargs:
            model_inputs["max_seqlen"] = kwargs["max_seqlen"]
            
        return model_inputs

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        audio_features: torch.FloatTensor = None,
        audio_attention_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        if inputs_embeds is None:
            # 1. Get initial text embeddings
            inputs_embeds = self.get_input_embeddings()(input_ids)

        # Only process audio if the audio tokens are present in input_ids
        if input_ids is not None and audio_features is not None and (input_ids == self.audio_token_index).any():
            # 2. Extract audio latents
            audio_outputs = self.audio_encoder(audio_features)
            audio_hidden_states = audio_outputs.last_hidden_state
            audio_latents = self.multi_modal_projector(audio_hidden_states)
                
            # 3. Infill audio latents into word embeddings using masked_scatter
            special_audio_mask = (input_ids == self.audio_token_index)
            
            if audio_attention_mask is not None:
                audio_seq_lengths = audio_attention_mask.sum(dim=-1).to(torch.long)
                audio_output_lengths = self._get_audio_output_lengths(audio_seq_lengths)
                
                max_seq_len = audio_latents.shape[1]
                seq_range = (
                    torch.arange(0, max_seq_len, dtype=audio_output_lengths.dtype, device=audio_output_lengths.device)
                    .unsqueeze(0)
                    .expand(audio_latents.shape[0], max_seq_len)
                )
                lengths_expand = audio_output_lengths.unsqueeze(1).expand(audio_latents.shape[0], max_seq_len)
                downsampled_mask = seq_range < lengths_expand
                
                source = audio_latents[downsampled_mask]
            else:
                source = audio_latents.reshape(-1, audio_latents.size(-1))

            n_audio_tokens = (input_ids == self.config.audio_token_id).sum().item()
            n_audio_features = audio_features.shape[0]
            torch_compilable_check(
                n_audio_tokens == n_audio_features,
                f"Audio features and audio tokens do not match, tokens: {n_audio_tokens}, features: {n_audio_features}",
            )
            
            # Use masked_scatter to insert the valid audio tokens (out-of-place is safer)
            inputs_embeds = inputs_embeds.masked_scatter(special_audio_mask.unsqueeze(-1), source.to(inputs_embeds.dtype))

        # 5. Forward through the language model
        return self.language_model(
            input_ids=None, # Already using inputs_embeds
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )