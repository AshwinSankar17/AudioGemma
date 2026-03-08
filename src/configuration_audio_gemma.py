from typing import Union

from transformers import AutoConfig, PretrainedConfig, WhisperConfig


class AudioGemmaConfig(PretrainedConfig):
    model_type = "audio_gemma"
    is_composition = True

    def __init__(
        self,
        audio_config=None,
        text_config=None,
        audio_token_index=256000,
        audio_bos_token_index=256001,
        audio_eos_token_index=256002,
        downsample_factor=4,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if audio_config is None:
            audio_config = WhisperConfig().to_dict()
        if text_config is None:
            # Default to a generic small config if none provided, 
            # though usually this will be passed explicitly.
            text_config = AutoConfig.for_model("gemma3").to_dict()

        if isinstance(audio_config, dict):
            self.audio_config = WhisperConfig(**audio_config)
        else:
            self.audio_config = audio_config

        if isinstance(text_config, dict):
            self.text_config = AutoConfig.from_dict(text_config)
        else:
            self.text_config = text_config

        self.audio_token_index = audio_token_index
        self.audio_bos_token_index = audio_bos_token_index
        self.audio_eos_token_index = audio_eos_token_index
        self.downsample_factor = downsample_factor

    def to_dict(self):
        output = super().to_dict()
        output["audio_config"] = self.audio_config.to_dict()
        output["text_config"] = self.text_config.to_dict()
        return output
