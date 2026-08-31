"""Local Qwen policy for the QueryForge V2 JSON-action protocol.

The policy deliberately knows nothing about task gold answers.  It only turns
the public Harness message history into one model completion per action.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def load_qwen_tokenizer(model_path: str | Path):
    """Load the chat-template tokenizer without allocating model weights."""
    from transformers import AutoProcessor, AutoTokenizer
    path = Path(model_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Qwen model directory not found: {path}")
    try:
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        tokenizer = processor.tokenizer
    except (ValueError, OSError):
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        processor = tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return processor, tokenizer


def load_qwen(model_path: str | Path, *, adapter_path: str | Path | None = None, load_in_4bit: bool = True):
    """Load either a text Qwen checkpoint or the Qwen3.5 multimodal text path.

    Imports live here so dataset/unit-test utilities do not require CUDA,
    transformers, or bitsandbytes merely to be imported.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, BitsAndBytesConfig

    path = Path(model_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Qwen model directory not found: {path}")
    quantization = None
    if load_in_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
    common = {"local_files_only": True, "device_map": "auto", "torch_dtype": torch.bfloat16}
    if quantization is not None:
        common["quantization_config"] = quantization
    processor, tokenizer = load_qwen_tokenizer(path)
    # Qwen3.5 uses its ImageTextToText class even on the pure-text route; normal
    # Qwen checkpoints use the causal-LM route.
    try:
        model = AutoModelForImageTextToText.from_pretrained(path, **common)
    except (ValueError, OSError):
        model = AutoModelForCausalLM.from_pretrained(path, **common)
    if adapter_path is not None:
        from peft import PeftModel
        adapter = Path(adapter_path)
        if not adapter.is_dir():
            raise FileNotFoundError(f"LoRA adapter directory not found: {adapter}")
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    return model, processor, tokenizer


class QwenPolicy:
    """One deterministic/stochastic completion per Harness turn."""

    def __init__(self, model_path: str | Path, *, adapter_path: str | Path | None = None,
                 temperature: float = 0.0, max_new_tokens: int = 256, load_in_4bit: bool = True) -> None:
        self.model, self.processor, self.tokenizer = load_qwen(
            model_path, adapter_path=adapter_path, load_in_4bit=load_in_4bit
        )
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.model.eval()

    def next_action(self, messages: list[dict[str, Any]]) -> str:
        import torch

        encoded = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
            enable_thinking=False,
        )
        device = next(self.model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        prompt_length = encoded["input_ids"].shape[1]
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            kwargs.update({"temperature": self.temperature, "top_p": 0.95, "top_k": 50})
        with torch.inference_mode():
            generated = self.model.generate(**encoded, **kwargs)
        return self.tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True).strip()
