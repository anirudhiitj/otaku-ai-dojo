"""
Loss Functions - OTAKU AI DOJO
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingCE(nn.Module):
    """Cross-entropy with label smoothing. Reduces overfit to training styles."""
    def __init__(self, num_classes: int, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_prob = F.log_softmax(pred, dim=-1)
        # Smooth distribution: (1 - e) * one_hot + e / K
        with torch.no_grad():
            smooth = torch.full_like(log_prob, self.smoothing / (self.num_classes - 1))
            smooth.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return -(smooth * log_prob).sum(dim=-1).mean()


class FocalLoss(nn.Module):
    """Focal loss to focus on hard/rare classes. Useful for imbalanced 630-class setting."""
    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.1):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(pred, target, label_smoothing=self.label_smoothing, reduction="none")
        pt = torch.exp(-ce)
        focal = (1 - pt) ** self.gamma * ce
        return focal.mean()


def build_loss(loss_type: str = "label_smoothing", num_classes: int = 630, **kwargs) -> nn.Module:
    if loss_type == "label_smoothing":
        return LabelSmoothingCE(num_classes, smoothing=kwargs.get("smoothing", 0.1))
    elif loss_type == "focal":
        return FocalLoss(gamma=kwargs.get("gamma", 2.0),
                         label_smoothing=kwargs.get("smoothing", 0.1))
    elif loss_type == "ce":
        return nn.CrossEntropyLoss(label_smoothing=kwargs.get("smoothing", 0.0))
    else:
        raise ValueError(f"Unknown loss: {loss_type}")
