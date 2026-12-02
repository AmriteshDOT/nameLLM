"""f_2a: Autoregressive Decoder-Only LLM Classifier via 4-bit NF4 QLoRA (T4x2 16GB FP16 safe).
Grounded in Macko (2025) / arXiv:2508.01656v2 showing QLoRA Qwen3-Base outperforms MLM encoders on LLM AA."""
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn

from src.constants import NUM_CLASSES


@dataclass
class DecoderLoRAConfig:
    model_name_or_path: str = "Qwen/Qwen3-4B-Base"
    max_length: int = 512
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    )
    use_4bit: bool = True
    lr: float = 1.5e-4
    epochs: int = 4


def build_qlora_sequence_classifier(cfg: DecoderLoRAConfig, local_files_only: bool = True) -> nn.Module:
    """Instantiates an 18-way CausalLM sequence classifier with FP16 compute dtype for NVIDIA T4x2."""
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    quant_cfg = None
    if cfg.use_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,  # T4 Turing sm_75: FP16 Tensor Cores (no native BF16)
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name_or_path,
        num_labels=NUM_CLASSES,
        quantization_config=quant_cfg,
        torch_dtype=torch.float16,
        local_files_only=local_files_only,
        device_map="auto",
    )
    if cfg.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        modules_to_save=["score"],
    )
    return get_peft_model(model, lora_cfg)
