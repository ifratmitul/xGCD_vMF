"""Concept losses for the CBL — shared by Stage 1 and Stage 2.

Faithful port of VLG-CBM's loss module (sample-code-vlg-cbm/loss.py): multi-label BCE
with optional automatic positive-weighting for sparse concept positives, plus the TwoWay
loss alternative.

Used in two places:
  - Stage 1 (CBL pre-training): the training objective L_BCE (draft Eq. 6).
  - Stage 2 (GCD): the concept-fidelity regulariser L_fidelity = alpha * BCE(CBL_logits, o_i)
    (draft Eq. 8), which reuses the exact same loss.

The loss takes CBL *logits* (pre-sigmoid) and binary concept targets o_i; BCEWithLogitsLoss
applies the sigmoid internally. `concept_counts` are the per-concept positive counts over
the train split (count-filtered so every kept concept has count >= 1, so the auto-weight
ratio is well defined without clamping — matching VLG-CBM).
"""
from typing import List

import torch
import torch.nn as nn

nINF = -100


class TwoWayLoss(nn.Module):
    """VLG-CBM TwoWayLoss (loss.py). Alternative to BCE; not used by default."""

    def __init__(self, Tp=4.0, Tn=1.0):
        super().__init__()
        self.Tp = Tp
        self.Tn = Tn

    def forward(self, x, y):
        class_mask = (y > 0).any(dim=0)
        sample_mask = (y > 0).any(dim=1)

        pmask = y.masked_fill(y <= 0, nINF).masked_fill(y > 0, float(0.0))
        plogit_class = torch.logsumexp(-x / self.Tp + pmask, dim=0).mul(self.Tp)[class_mask]
        plogit_sample = torch.logsumexp(-x / self.Tp + pmask, dim=1).mul(self.Tp)[sample_mask]

        nmask = y.masked_fill(y != 0, nINF).masked_fill(y == 0, float(0.0))
        nlogit_class = torch.logsumexp(x / self.Tn + nmask, dim=0).mul(self.Tn)[class_mask]
        nlogit_sample = torch.logsumexp(x / self.Tn + nmask, dim=1).mul(self.Tn)[sample_mask]

        return torch.nn.functional.softplus(nlogit_class + plogit_class).mean() + \
            torch.nn.functional.softplus(nlogit_sample + plogit_sample).mean()


def get_cbl_loss(loss_type: str, num_concepts: int, num_samples: int,
                 concept_counts: List[float], cbl_pos_weight: float = 1.0,
                 cbl_auto_weight: bool = True, tp: float = 4.0, device: str = "cuda"):
    """Mirror of VLG-CBM loss.get_loss. Returns a loss module mapping (logits, o_i) -> scalar."""
    if loss_type == "bce":
        if cbl_auto_weight:
            pos_count = torch.tensor(concept_counts, dtype=torch.float32, device=device)
            neg_count = num_samples - pos_count
            scale = (neg_count / pos_count) * cbl_pos_weight
            print(f"[concept_loss] auto pos_weight: mean={scale.mean():.2f} "
                  f"min={scale.min():.2f} max={scale.max():.2f}")
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=scale).to(device)
        else:
            loss_fn = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([cbl_pos_weight] * num_concepts, device=device)).to(device)
    elif loss_type == "twoway":
        loss_fn = TwoWayLoss(Tp=tp)
    else:
        raise NotImplementedError(f"Loss {loss_type} is not implemented")
    return loss_fn
