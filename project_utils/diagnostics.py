"""Shared training diagnostics for xGCD (Stage 1 + Stage 2).

Concept-space and optimisation health metrics that make silent failures visible:
collapsing/saturating concept activations, near-zero activation norm (which makes the
L2-normalisation to c_hat ill-conditioned), and exploding gradients. vMF-mixture
diagnostics live separately in `project_utils/vmf.py:diagnostics` (they need the model).
"""
import torch


@torch.no_grad()
def concept_health(probs):
    """Health of raw sigmoid concept activations c ∈ (0,1)^C (pre-normalisation).

    `probs` = sigmoid(CBL logits) for a batch [B, C]. Returns a flat {name: float} dict.
    Catches: activations saturating to 0/1, loss of concept diversity, and near-zero
    norm rows (c_hat = c/‖c‖ becomes unstable as ‖c‖ → 0)."""
    cnorm = probs.norm(dim=1)
    return {
        "concept/act_mean": float(probs.mean()),
        "concept/density_gt0.5": float((probs > 0.5).float().sum(1).mean()),  # avg #active concepts
        "concept/frac_saturated_gt0.95": float((probs > 0.95).float().mean()),
        "concept/frac_near0_lt0.05": float((probs < 0.05).float().mean()),
        "concept/cnorm_mean": float(cnorm.mean()),
        "concept/cnorm_min": float(cnorm.min()),
    }


@torch.no_grad()
def grad_norm(params):
    """L2 norm of the concatenated gradients of `params` (None grads skipped)."""
    grads = [p.grad.detach().norm() for p in params if p.grad is not None]
    if not grads:
        return 0.0
    return float(torch.norm(torch.stack(grads)))
