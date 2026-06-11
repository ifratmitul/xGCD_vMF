"""Shared feature / activation extraction for xGCD (Stage 1 + Stage 2).

A thin, model-agnostic primitive: forward a loader through any callable `model` and
collect outputs + labels + uq_idxs. The `model` may be:
  - the bare backbone           -> raw [CLS] features        (Stage 1 CBL pre-training)
  - backbone + CBL (+ sigmoid)  -> concept activations       (Stage 2 E-step / init)

Batch tuples may be 3-element ``(img, label, uq_idx)`` (e.g. CustomCIFAR10) or 4-element
``(img, label, uq_idx, is_label)`` (GPC's MergedDataset); only the first three are read.

Dataset-specific concerns are intentionally left to the caller, because they differ by
stage and would make a shared helper wrong:
  - Stage 1 asserts ``uq_idxs == 0..N-1`` (full dataset) for annotation alignment.
  - Stage 2 splits features by ``labelled_length`` and remaps uq_idxs.
"""
import torch
import torch.nn.functional as F
from tqdm import tqdm


@torch.no_grad()
def extract_features(model, loader, device="cuda", normalize=False, desc="Extracting features"):
    """Forward `loader` through `model`; return (feats, labels, uq_idxs) on CPU.

    Args:
        model: any callable mapping a batch of images -> [B, D] tensor.
        loader: DataLoader yielding (img, label, uq_idx[, is_label]).
        normalize: if True, L2-normalise each output vector (e.g. for cosine geometry).
    """
    feats, labels, uq_idxs = [], [], []
    for batch in tqdm(loader, desc=desc):
        images, lbl, uq = batch[0], batch[1], batch[2]
        out = model(images.to(device, non_blocking=True))
        if normalize:
            out = F.normalize(out, dim=-1)
        feats.append(out.cpu())
        labels.append(lbl)
        uq_idxs.append(uq)
    return torch.cat(feats), torch.cat(labels), torch.cat(uq_idxs)
