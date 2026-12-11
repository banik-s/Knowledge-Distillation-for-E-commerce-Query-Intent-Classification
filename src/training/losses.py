"""Knowledge distillation loss functions for soft-label KL divergence training."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftKLDivLoss(nn.Module):
    """Temperature-scaled soft-label KL divergence loss with optional CE blend."""

    def __init__(
        self,
        temperature: float = 2.0,
        alpha: float = 1.0,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.eps = float(eps)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_probs: torch.Tensor,
        hard_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute T^2 * KL(p_T || q_T), optionally blended with hard-label CE."""
        # Clamp and re-normalize teacher probabilities to avoid log(0) without double-softmaxing
        safe_probs = torch.clamp(teacher_probs, min=self.eps)
        safe_probs = safe_probs / safe_probs.sum(dim=-1, keepdim=True)

        p_t = F.softmax(torch.log(safe_probs) / self.temperature, dim=-1)
        log_q_t = F.log_softmax(student_logits / self.temperature, dim=-1)
        kl_loss = (self.temperature ** 2) * F.kl_div(log_q_t, p_t, reduction="batchmean")

        if self.alpha < 1.0 and hard_labels is not None:
            ce_loss = F.cross_entropy(student_logits, hard_labels)
            return self.alpha * kl_loss + (1.0 - self.alpha) * ce_loss

        return kl_loss
