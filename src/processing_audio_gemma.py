from typing import List, Optional, Union

import numpy as np
import torch
from transformers import AutoTokenizer, ProcessorMixin, WhisperFeatureExtractor


class AudioGemmaProcessor(ProcessorMixin):
    attributes = ["feature_extractor", "tokenizer"]
    feature_extractor_class = "WhisperFeatureExtractor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, feature_extractor, tokenizer, chat_template=None):
        super().__init__(feature_extractor, tokenizer)
        self.audio_token = "<|audio|>"
        self.audio_bos = "<audio_bos>"
        self.audio_eos = "<audio_eos>"

        if chat_template is None:
            self.chat_template = (
                "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
                "{% set audio_count = namespace(value=0) %}"
                "{% for message in messages %}"
                "{{ '<start_of_turn>' + message['role'] + '\\n' }}"
                "{% if message['content'] is string %}"
                    "{{ message['content'] }}"
                "{% else %}"
                    "{% for content in message['content'] %}"
                        "{% if 'audio' in content or 'audio_url' in content or content['type'] == 'audio' %}"
                            "{% set audio_count.value = audio_count.value + 1 %}"
                            "{{ '\\n<|audio|>\\n' }}"
                        "{% elif content['type'] == 'text' %}"
                            "{{ content['text'] }}"
                        "{% endif %}"
                    "{% endfor %}"
                "{% endif %}"
                "{{ '<end_of_turn>\\n' }}"
                "{% endfor %}"
                "{% if add_generation_prompt %}{{ '<start_of_turn>model\\n' }}{% endif %}"
            )
        else:
            self.chat_template = chat_template

    def __call__(
        self,
        text: Optional[Union[str, List[str]]] = None,
        audio: Optional[Union[torch.Tensor, np.ndarray, List[torch.Tensor], List[np.ndarray]]] = None,
        sampling_rate: int = 16000,
        return_tensors: Optional[str] = "pt",
        return_token_type_ids: Optional[bool] = None,
        **kwargs,
    ):
        if audio is not None:
            if not isinstance(audio, (list, tuple)):
                audio = [audio]

            audio_features = self.feature_extractor(
                audio, sampling_rate=sampling_rate, return_tensors=return_tensors
            )

            # WhisperFeatureExtractor usually returns [total_audios, num_mel_bins, 3000]
            num_audios = audio_features.input_features.shape[0]
            num_mel_frames = audio_features.input_features.shape[-1]

            # Whisper encoder reduces 3000 -> 1500 (stride 2)
            # Our adapter reduces 1500 -> 375 (stride 4)
            # Total reduction is 8x from Mel frames.
            num_audio_tokens = num_mel_frames // 8

            if text is not None:
                def process_text(t):
                    for i in range(num_audios):
                        audio_prefix = f"Audio {i+1}: "
                        # The chat template already injects newlines around `<|audio|>`
                        # We just need to replace the tag with the formatted sequence.
                        replacement = f"{audio_prefix}{self.audio_bos}" + (self.audio_token * num_audio_tokens) + f"{self.audio_eos}"
                        # Replace the first occurrence of <|audio|> with the formatted string
                        t = t.replace(self.audio_token, replacement, 1)
                    return t                    
                if isinstance(text, str):
                    text = process_text(text)
                elif isinstance(text, list):
                    text = [process_text(t) for t in text]

        inputs = self.tokenizer(text, return_tensors=return_tensors, return_token_type_ids=return_token_type_ids, **kwargs)
        
        if audio is not None:
            inputs["audio_features"] = audio_features.input_features
            
        return inputs

    @property
    def model_input_names(self):
        return ["input_ids", "attention_mask", "audio_features", "token_type_ids"]