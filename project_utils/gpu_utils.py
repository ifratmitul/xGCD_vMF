"""Single-/multi-GPU helpers for xGCD.

Auto-detection: 0 visible CUDA devices -> CPU; 1 -> single GPU; >1 -> nn.DataParallel
(batches split across all visible GPUs, outputs gathered on the primary device before the
loss is computed). DataParallel is correct for this codebase because every loss term
(InfoNCE negatives, PCL, fidelity) and the vMF E-step operate on the *gathered full batch*
in the training script, not inside the model forward — so global-batch semantics are
preserved. ViT uses LayerNorm (no BatchNorm), so there is no SyncBN concern.

Control which GPUs are visible with CUDA_VISIBLE_DEVICES (set by job.yml / the launcher);
this module simply uses whatever torch reports.
"""
import torch
import torch.nn as nn


def num_visible_gpus() -> int:
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def maybe_data_parallel(module, logger=None):
    """Wrap `module` in nn.DataParallel iff >1 GPU is visible. Returns the (maybe wrapped)
    module; the original sub-modules keep their identity (DataParallel shares parameters),
    so optimizer param groups / state_dict built from the originals still work."""
    n = num_visible_gpus()
    if n > 1:
        msg = f"[gpu] {n} GPUs visible -> nn.DataParallel over {list(range(n))}"
        module = nn.DataParallel(module)
    elif n == 1:
        msg = "[gpu] 1 GPU visible -> single-device"
    else:
        msg = "[gpu] no CUDA -> CPU"
    (logger.info if logger else print)(msg)
    return module
