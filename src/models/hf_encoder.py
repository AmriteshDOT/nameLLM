"""f_1: Bidirectional Encoder (DeBERTa-v3-large / ModernBERT-large) with:
- Mean + Attention Pooling over token hidden states
- Multi-Sample Dropout (Inoue, 2019)
- Hierarchical Auxiliary Loss (18-class model + 6-class provider + Supervised Contrastive Loss; Khosla et al., 2020)
- Layer-Wise Learning Rate Decay (LLRD) + Adversarial Weight Perturbation (AWP; Wu et al., 2020)
- FP16 Mixed Precision tuned for Kaggle NVIDIA T4x2 (sm_75, no BF16)."""
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import NUM_CLASSES, PROVIDERS, CLASS_TO_PROVIDER_IDX


@dataclass
class EncoderConfig:
    model_name_or_path: str = "microsoft/deberta-v3-large"
    max_length: int = 512
    lr: float = 1.5e-5
    head_lr: float = 1.0e-4
    llrd_decay: float = 0.92
    weight_decay: float = 0.02
    label_smoothing: float = 0.05
    provider_aux_weight: float = 0.20
    supcon_weight: float = 0.15
    supcon_temp: float = 0.10
    awp_lr: float = 1e-4
    awp_eps: float = 1e-2
    awp_start_epoch: int = 2
    epochs: int = 6
    batch_size: int = 8
    grad_accum: int = 2


class AttentionPool(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = self.attn(hidden).squeeze(-1)
        weights = weights.masked_fill(mask == 0, -1e4)
        probs = torch.softmax(weights, dim=-1).unsqueeze(-1)
        return (hidden * probs).sum(dim=1)


class HierarchicalStyleEncoder(nn.Module):
    """Jointly predicts 18 fine-grained LLMs, 6 provider families, and L2-normalized style embeddings."""

    def __init__(self, backbone_path: str, local_files_only: bool = True):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        cfg = AutoConfig.from_pretrained(backbone_path, local_files_only=local_files_only)
        cfg.update({"output_hidden_states": False, "hidden_dropout_prob": 0.1, "attention_probs_dropout_prob": 0.1})
        self.backbone = AutoModel.from_pretrained(backbone_path, config=cfg, local_files_only=local_files_only)
        h = cfg.hidden_size

        self.attn_pool = AttentionPool(h)
        self.norm = nn.LayerNorm(h * 2)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.model_head = nn.Linear(h * 2, NUM_CLASSES)
        self.provider_head = nn.Linear(h * 2, len(PROVIDERS))
        self.proj_head = nn.Sequential(nn.Linear(h * 2, 256), nn.GELU(), nn.Linear(256, 128))
        self.register_buffer("class_to_provider", torch.tensor(CLASS_TO_PROVIDER_IDX, dtype=torch.long))

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask_f = attention_mask.unsqueeze(-1).float()
        mean_pool = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        attn_pool = self.attn_pool(out, attention_mask)
        return self.norm(torch.cat([mean_pool, attn_pool], dim=-1))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.encode(input_ids, attention_mask)
        logits = sum(self.model_head(d(feat)) for d in self.dropouts) / len(self.dropouts)
        prov_logits = self.provider_head(self.dropouts[0](feat))
        z = F.normalize(self.proj_head(feat), dim=-1)
        return {"logits": logits, "provider_logits": prov_logits, "z": z}


def supervised_contrastive_loss(z: torch.Tensor, labels: torch.Tensor, temp: float = 0.10) -> torch.Tensor:
    """Khosla et al. (NeurIPS 2020) SupCon loss pulling same-LLM passages together across prompts."""
    sim = torch.matmul(z, z.T) / temp
    eye = torch.eye(len(labels), device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    if not pos_mask.any():
        return z.new_tensor(0.0)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_counts = pos_mask.sum(dim=1).clamp(min=1)
    loss_i = -(log_prob * pos_mask.float()).sum(dim=1) / pos_counts
    valid = pos_mask.any(dim=1)
    return loss_i[valid].mean()


def compute_hierarchical_loss(
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    class_to_provider: torch.Tensor,
    cfg: EncoderConfig,
) -> torch.Tensor:
    loss_ce = F.cross_entropy(outputs["logits"], labels, label_smoothing=cfg.label_smoothing)
    prov_labels = class_to_provider[labels]
    loss_prov = F.cross_entropy(outputs["provider_logits"], prov_labels)
    loss_sc = supervised_contrastive_loss(outputs["z"], labels, temp=cfg.supcon_temp)
    return loss_ce + cfg.provider_aux_weight * loss_prov + cfg.supcon_weight * loss_sc


class AWP:
    """Adversarial Weight Perturbation (Wu et al., NeurIPS 2020) for flat loss basins on small N=2,699."""

    def __init__(self, model: nn.Module, adv_lr: float = 1e-4, adv_eps: float = 1e-2):
        self.model = model
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self.backup: dict[str, torch.Tensor] = {}

    def perturb(self) -> None:
        for name, p in self.model.named_parameters():
            if p.requires_grad and p.grad is not None and "weight" in name:
                self.backup[name] = p.data.clone()
                grad_norm = torch.norm(p.grad)
                w_norm = torch.norm(p.data.detach())
                if grad_norm > 1e-12 and not torch.isnan(grad_norm):
                    r_at = self.adv_lr * p.grad / (grad_norm + 1e-8) * (w_norm + 1e-8)
                    p.data.add_(r_at)
                    diff = torch.clamp(p.data - self.backup[name], -self.adv_eps, self.adv_eps)
                    p.data.copy_(self.backup[name] + diff)

    def restore(self) -> None:
        for name, p in self.model.named_parameters():
            if name in self.backup:
                p.data.copy_(self.backup[name])
        self.backup.clear()
