"""Shared ViT backbone for xGCD: ViT-B/16 pre-loaded with DINO weights.

This is the single source of truth for the backbone, used everywhere a backbone is
needed:
  - Stage 1 (CBL pre-training): frozen, used to extract [CLS] embeddings.
  - Stage 2 (GCD in concept space): same backbone, but the LAST transformer block is
    fine-tuned (draft 1.3); all other blocks stay frozen.

"Backbone" = the ViT-B/16 *architecture* (models/vision_transformer.py: vit_base, the
empty network) + the *DINO* self-supervised pretrained *weights* loaded into it. The
architecture and weights are separate things; this class combines them in one place so
both stages load identical weights and feature semantics.

Mirrors VLG-CBM's `Backbone` wrapper (sample-code-vlg-cbm/cbm.py), adapted to GPC's
DINO ViT and its `grad_from_block` last-block fine-tuning convention.

Usage:
    # Stage 1 (frozen): grad_from_block=None -> all params frozen, eval mode
    bb = ViTBackbone('vit_base', 16, grad_from_block=None, device=device)
    # Stage 2 (fine-tune last block): grad_from_block=11 (ViT-B has 12 blocks: 0..11)
    bb = ViTBackbone('vit_base', 16, grad_from_block=11, device=device)
    feats = bb(images)                      # [B, bb.output_dim]  (the [CLS] token)
    tfm = ViTBackbone.eval_transform(224)   # deterministic transform for extraction/eval
"""
import os

import torch
import torch.nn as nn
from torchvision import transforms

from models import vision_transformer as vits

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_EMBED_DIM = {"vit_tiny": 192, "vit_small": 384, "vit_base": 768}
_DINO_HUB = {
    ("vit_base", 16): "dino_vitb16",
    ("vit_small", 16): "dino_vits16",
    ("vit_small", 8): "dino_vits8",
    ("vit_base", 8): "dino_vitb8",
}


class ViTBackbone(nn.Module):
    def __init__(self, arch: str = "vit_base", patch_size: int = 16,
                 pretrain_path: str = None, grad_from_block: int = None,
                 device: str = "cuda"):
        super().__init__()
        self.arch = arch
        self.patch_size = patch_size
        self.output_dim = _EMBED_DIM[arch]

        # 1) architecture (no weights) from vision_transformer.py
        self.model = vits.__dict__[arch](patch_size=patch_size)

        # 2) DINO pretrained weights -> loaded into the architecture
        if pretrain_path is None:
            hub_name = _DINO_HUB[(arch, patch_size)]
            print(f"[ViTBackbone] loading DINO weights '{hub_name}' from torch hub...")
            dino = torch.hub.load("facebookresearch/dino:main", hub_name, pretrained=True)
            state_dict = dino.state_dict()
        else:
            print(f"[ViTBackbone] loading weights from {pretrain_path}")
            state_dict = torch.load(pretrain_path, map_location="cpu")
        msg = self.model.load_state_dict(state_dict, strict=False)
        print(f"[ViTBackbone] {arch}/{patch_size} load: {msg}")

        self.grad_from_block = grad_from_block
        self.set_trainable_blocks(grad_from_block)
        self.to(device)

    def set_trainable_blocks(self, grad_from_block):
        """Freeze everything, then (Stage 2) unfreeze transformer blocks >= grad_from_block.

        grad_from_block=None -> fully frozen + eval mode (Stage 1 / feature extraction).
        grad_from_block=k    -> only blocks k..last are trainable (e.g. k=11 = last block).
        """
        for p in self.model.parameters():
            p.requires_grad = False
        if grad_from_block is None:
            self.model.eval()
            self.frozen = True
            return
        for name, p in self.model.named_parameters():
            if "blocks." in name:
                try:
                    block_num = int(name.split("blocks.")[1].split(".")[0])
                except (IndexError, ValueError):
                    continue
                if block_num >= grad_from_block:
                    p.requires_grad = True
        self.frozen = False

    def forward(self, x):
        return self.model(x)  # [B, output_dim] (the [CLS] token)

    def save_model(self, save_dir: str, name: str = "backbone.pt"):
        torch.save(self.model.state_dict(), os.path.join(save_dir, name))

    def load_weights(self, path: str, device: str = "cuda"):
        self.model.load_state_dict(torch.load(path, map_location=device))
        return self

    @staticmethod
    def eval_transform(image_size: int = 224, crop_pct: float = 0.875):
        """Deterministic resize / center-crop / normalize for feature extraction + eval."""
        resize = int(image_size / crop_pct)
        return transforms.Compose([
            transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
