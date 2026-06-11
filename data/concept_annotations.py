"""Concept vocabulary + Grounding-DINO annotation -> binary concept vector o_i.

Ported/adapted from VLG-CBM (sample-code-vlg-cbm/data-utils.py: format_concept,
get_concepts; concept_dataset.py: __getitem__all / get_filtered_concepts_and_counts).

The annotation JSONs (data/annotations/<dataset>_<split>/{idx}.json) store raw
Grounding-DINO detections: a list whose first element is {"img_path": ...} and whose
remaining elements are {"label","logit","box"}. The binary vector o_i is computed on
the fly: keep detections with logit > confidence_threshold, format their labels, then
o_i[c] = 1 iff concept c is among the detected labels.

`idx` indexes the torchvision dataset order, which equals GPC's `uq_idx`, so o_i for a
GPC sample is read from `{uq_idx}.json`.
"""
import os
import json
from typing import List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm


def format_concept(s: str) -> str:
    """Normalise a concept/label string (VLG-CBM data-utils.format_concept)."""
    s = s.lower()
    s = s.replace("-", " ").replace(",", " ").replace(".", " ").replace("(", " ").replace(")", " ")
    if s[:2] == "a ":
        s = s[2:]
    elif s[:3] == "an ":
        s = s[3:]
    return " ".join(s.split())


def load_concepts(concept_file: str, filter_file: Optional[str] = None) -> List[str]:
    """Read a concept-set file, format + dedupe (order-preserving), optional filter list."""
    with open(concept_file) as f:
        concepts = f.read().split("\n")
    concepts = [c for c in concepts if c.strip()]
    concepts = list(dict.fromkeys(format_concept(c) for c in concepts))

    if filter_file and os.path.exists(filter_file):
        with open(filter_file) as f:
            to_filter = f.read().split("\n")
        to_filter = {format_concept(c) for c in to_filter if c.strip()}
        concepts = [c for c in concepts if c not in to_filter]
    return concepts


def detected_concepts(json_path: str, confidence_threshold: float) -> set:
    """Set of formatted concept labels detected in one image above the threshold."""
    with open(json_path) as f:
        data = json.load(f)
    out = set()
    for box in data[1:]:  # data[0] is {"img_path": ...}
        if box.get("logit", 0.0) > confidence_threshold:
            out.add(format_concept(box["label"]))
    return out


def build_concept_matrix(
    annotation_dir: str,
    n_images: int,
    concepts: List[str],
    confidence_threshold: float = 0.10,
    desc: str = "Building o_i",
) -> torch.Tensor:
    """[n_images, len(concepts)] float {0,1} matrix, row i from `{i}.json`."""
    concept_to_idx = {c: j for j, c in enumerate(concepts)}
    mat = torch.zeros(n_images, len(concepts), dtype=torch.float32)
    missing = 0
    for i in tqdm(range(n_images), desc=desc):
        path = os.path.join(annotation_dir, f"{i}.json")
        if not os.path.exists(path):
            missing += 1
            continue
        for c in detected_concepts(path, confidence_threshold):
            j = concept_to_idx.get(c)
            if j is not None:
                mat[i, j] = 1.0
    if missing:
        print(f"[concept_annotations] WARNING: {missing}/{n_images} annotation files missing in {annotation_dir}")
    return mat


def filter_concepts_by_count(
    raw_concepts: List[str],
    annotation_dir: str,
    n_images: int,
    confidence_threshold: float = 0.10,
) -> Tuple[List[str], List[int], torch.Tensor]:
    """Drop concepts never detected in the train split (VLG-CBM count filter).

    Returns (kept_concepts, kept_counts, matrix_over_kept_concepts).
    """
    mat = build_concept_matrix(annotation_dir, n_images, raw_concepts, confidence_threshold,
                               desc="Counting concepts")
    counts = mat.sum(dim=0).long()
    keep = counts > 0
    kept_concepts = [c for c, k in zip(raw_concepts, keep.tolist()) if k]
    kept_counts = counts[keep].tolist()
    kept_mat = mat[:, keep]
    print(f"[concept_annotations] kept {len(kept_concepts)}/{len(raw_concepts)} concepts "
          f"(dropped {len(raw_concepts) - len(kept_concepts)} with 0 detections)")
    return kept_concepts, kept_counts, kept_mat


def save_concepts(concepts: List[str], counts: List[int], save_dir: str):
    with open(os.path.join(save_dir, "concepts.txt"), "w") as f:
        f.write("\n".join(concepts))
    with open(os.path.join(save_dir, "concept_counts.txt"), "w") as f:
        f.write("\n".join(f"{c} {n}" for c, n in zip(concepts, counts)))


def read_concepts(load_dir: str) -> List[str]:
    with open(os.path.join(load_dir, "concepts.txt")) as f:
        return [c for c in f.read().split("\n") if c.strip()]


def topk_concepts(activation: np.ndarray, concepts: List[str], k: int = 5):
    """Top-k (concept, score) pairs for one activation vector — used for explanations."""
    idx = np.argsort(-activation)[:k]
    return [(concepts[i], float(activation[i])) for i in idx]
