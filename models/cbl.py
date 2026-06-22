"""Concept Bottleneck Layer (CBL) for xGCD Stage 1.

Ported from VLG-CBM's `ConceptLayer` (sample-code-vlg-cbm/cbm.py). Maps a frozen
backbone embedding (DINO ViT-B/16 [CLS], 768-d) to C concept logits. A sigmoid is
applied outside this module (BCE-with-logits in training; explicit sigmoid for
activations). With `num_hidden=1` (VLG-CBM default) the architecture is
`in -> C -> ReLU -> C`; `num_hidden=0` is a single linear map (draft Eq. 5).
"""
import os
import json

import torch
import torch.nn as nn


class ConceptLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, num_hidden: int = 1, bias: bool = True):
        super().__init__()
        layers = [nn.Linear(in_features, out_features, bias=bias)]
        for _ in range(num_hidden):
            layers.append(nn.ReLU())
            layers.append(nn.Linear(out_features, out_features, bias=bias))
        self.model = nn.Sequential(*layers)
        self.in_features = in_features
        self.out_features = out_features
        self.num_hidden = num_hidden

    def forward(self, x):
        return self.model(x)

    def save_model(self, save_dir: str):
        torch.save(self.state_dict(), os.path.join(save_dir, "cbl.pt"))
        meta = {"in_features": self.in_features, "out_features": self.out_features,
                "num_hidden": self.num_hidden}
        with open(os.path.join(save_dir, "cbl_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def from_pretrained(cls, load_dir: str, device: str = "cuda"):
        with open(os.path.join(load_dir, "cbl_meta.json"), "r") as f:
            meta = json.load(f)
        model = cls(meta["in_features"], meta["out_features"], num_hidden=meta["num_hidden"])
        model.load_state_dict(torch.load(os.path.join(load_dir, "cbl.pt"), map_location=device))
        return model.to(device)


class ConceptModel(nn.Module):
    """backbone + CBL as one module: image batch -> concept logits [B, C].

    Combining them lets `nn.DataParallel` wrap a single module (one scatter/gather per
    forward). Sigmoid / L2-normalisation are applied by the caller on the gathered output,
    so all loss math stays on the full batch on the primary device. The sub-modules are
    kept as attributes (`.backbone`, `.cbl`) so the dual-LR optimizer and checkpointing can
    reference the original parameters directly, with or without the DataParallel wrapper."""

    def __init__(self, backbone, cbl):
        super().__init__()
        self.backbone = backbone
        self.cbl = cbl

    def forward(self, x):
        return self.cbl(self.backbone(x))   # logits [B, C]
