"""xGCD Stage 1: Concept Bottleneck Layer (CBL) pre-training.

Trains g_phi: R^768 -> R^C (sigmoid, BCE) on FROZEN DINO ViT-B/16 [CLS] features
against VLG-CBM Grounding-DINO concept annotations, over the FULL CIFAR-10 train set
(labelled + unlabelled alike — concept presence needs no class label). Follows the
VLG-CBM recipe (BCE + auto positive-weighting, 1-hidden ConceptLayer).

The backbone is frozen, so [CLS] features and o_i are computed once in memory and the
CBL trains on them. Outputs are just the Stage-1 product consumed by Stage 2: the CBL
checkpoint (cbl.pt) and concepts.txt. No activations are cached — Stage 2 recomputes
concept activations on the fly each epoch (the last ViT block + CBL are fine-tuned).
A sanity report (per-concept mAP, concept density, top-5 concepts for known & novel
class samples) is printed at the end.

Run:
    python -m methods.cbl_pretraining.train_cbl --dataset_name cifar10
"""
import argparse
import datetime
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.backbone import ViTBackbone
from models.cbl import ConceptLayer
from data.cifar import CustomCIFAR10
from project_utils.feature_utils import extract_features
from project_utils.gpu_utils import maybe_data_parallel
from data.concept_annotations import (
    load_concepts, filter_concepts_by_count, build_concept_matrix,
    save_concepts, topk_concepts,
)
from project_utils.concept_loss import get_cbl_loss
from project_utils.diagnostics import concept_health, grad_norm
from project_utils.wandb_utils import add_wandb_args, init_wandb, wandb_log, wandb_finish
from config import (
    cifar_10_root, dino_pretrain_path, concept_set_paths, annotation_dir,
    concept_files_dir, cbl_save_dir,
)

# CIFAR-10 GCD split (matches GPC get_class_splits): known = 0..4, novel = 5..9
KNOWN_CLASSES = list(range(5))
NOVEL_CLASSES = list(range(5, 10))


# ----------------------------------------------------------------------------- #
# CBL training
# ----------------------------------------------------------------------------- #
def per_concept_map(logits, targets):
    """Mean average precision across concepts (sklearn). Diagnostic only."""
    try:
        from sklearn.metrics import average_precision_score
    except Exception:
        return float('nan')
    probs = torch.sigmoid(logits).numpy()
    y = targets.numpy()
    aps = []
    for j in range(y.shape[1]):
        if y[:, j].sum() > 0:  # AP undefined with no positives
            aps.append(average_precision_score(y[:, j], probs[:, j]))
    return float(np.mean(aps)) if aps else float('nan')


def train_cbl(cbl, train_feats, train_oi, val_feats, val_oi, loss_fn, args, device):
    cbl.to(device)
    if args.cbl_optimizer == 'adam':
        opt = torch.optim.Adam(cbl.parameters(), lr=args.cbl_lr, weight_decay=args.cbl_weight_decay)
    else:
        opt = torch.optim.SGD(cbl.parameters(), lr=args.cbl_lr, momentum=0.9,
                              weight_decay=args.cbl_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.cbl_epochs) \
        if args.cbl_scheduler == 'cosine' else None

    train_loader = DataLoader(TensorDataset(train_feats, train_oi),
                              batch_size=args.cbl_batch_size, shuffle=True)
    val_feats_d, val_oi_d = val_feats.to(device), val_oi.to(device)

    best_val, best_state = float('inf'), None
    for epoch in range(args.cbl_epochs):
        cbl.train()
        tot, gn_tot = 0.0, 0.0
        for feat, oi in train_loader:
            feat, oi = feat.to(device), oi.to(device)
            loss = loss_fn(cbl(feat), oi)
            if not torch.isfinite(loss):                # fail-fast: stop so the cause is found
                raise RuntimeError(
                    f"[Stage1 epoch {epoch}] non-finite CBL loss = {loss.item()}. "
                    f"Stopping instead of skipping — investigate (pos_weight / inputs / lr).")
            opt.zero_grad(); loss.backward()
            gn_tot += grad_norm(list(cbl.parameters()))
            opt.step()
            tot += loss.item()
        if sched is not None:
            sched.step()

        cbl.eval()
        with torch.no_grad():
            val_logits = cbl(val_feats_d)
            val_loss = loss_fn(val_logits, val_oi_d).item()
            health = concept_health(torch.sigmoid(val_logits))   # collapse/saturation on val
        mapsc = per_concept_map(val_logits.cpu(), val_oi)
        cur_lr = opt.param_groups[0]['lr']
        print(f"Epoch {epoch:3d} | train_bce {tot/len(train_loader):.4f} | "
              f"val_bce {val_loss:.4f} | val_mAP {mapsc:.4f} | "
              f"density {health['concept/density_gt0.5']:.1f} | grad_norm {gn_tot/max(1,len(train_loader)):.2f}")
        log_dict = {"stage1/train_bce": tot / len(train_loader), "stage1/val_bce": val_loss,
                    "stage1/val_mAP": mapsc, "stage1/lr": cur_lr,
                    "stage1/grad_norm_cbl": gn_tot / max(1, len(train_loader))}
        log_dict.update(health)
        wandb_log(args, log_dict, step=epoch)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in cbl.state_dict().items()}

    if best_state is not None:
        cbl.load_state_dict(best_state)
    print(f"Best val_bce {best_val:.4f}")
    return cbl


# ----------------------------------------------------------------------------- #
# Diagnostics
# ----------------------------------------------------------------------------- #
def sanity_report(cbl, test_feats, test_labels, test_oi, concepts, class_names, device):
    cbl.eval()
    with torch.no_grad():
        acts = torch.sigmoid(cbl(test_feats.to(device))).cpu().numpy()
    print("\n================ Stage 1 sanity report ================")
    print(f"avg active concepts (o_i, test):     {test_oi.sum(1).mean():.2f} / {len(concepts)}")
    print(f"avg predicted active (act>0.5, test):{(acts > 0.5).sum(1).mean():.2f} / {len(concepts)}")
    labels = test_labels.numpy()
    for split_name, classes in [("KNOWN", KNOWN_CLASSES), ("NOVEL", NOVEL_CLASSES)]:
        print(f"\n--- top-5 predicted concepts for {split_name} class samples ---")
        for c in classes:
            idxs = np.where(labels == c)[0]
            if len(idxs) == 0:
                continue
            i = int(idxs[0])
            top = topk_concepts(acts[i], concepts, k=5)
            top_str = ", ".join(f"{name}({score:.2f})" for name, score in top)
            print(f"  {class_names[c]:>12s}: {top_str}")
    print("=======================================================\n")


# ----------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="xGCD Stage 1: CBL pre-training")
    p.add_argument('--dataset_name', type=str, default='cifar10', choices=['cifar10'])
    p.add_argument('--confidence_threshold', type=float, default=0.10)
    p.add_argument('--num_hidden', type=int, default=1, help='CBL hidden layers (0 = linear, draft Eq.5)')
    p.add_argument('--cbl_epochs', type=int, default=20)
    p.add_argument('--cbl_lr', type=float, default=5e-4)
    p.add_argument('--cbl_weight_decay', type=float, default=1e-5)
    p.add_argument('--cbl_optimizer', type=str, default='sgd', choices=['sgd', 'adam'])
    p.add_argument('--cbl_scheduler', type=str, default=None, choices=[None, 'cosine'])
    p.add_argument('--cbl_batch_size', type=int, default=256)
    p.add_argument('--cbl_loss_type', type=str, default='bce', choices=['bce', 'twoway'])
    p.add_argument('--cbl_twoway_tp', type=float, default=4.0, help='Tp for TwoWay loss')
    p.add_argument('--cbl_pos_weight', type=float, default=1.0)
    p.add_argument('--cbl_auto_weight', action='store_true', default=True)
    p.add_argument('--no_auto_weight', dest='cbl_auto_weight', action='store_false')
    p.add_argument('--val_split', type=float, default=0.1)
    p.add_argument('--batch_size', type=int, default=256, help='feature-extraction batch size')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--image_size', type=int, default=224)
    p.add_argument('--crop_pct', type=float, default=0.875)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--exp_name', type=str, default=None,
                   help='If set, output dir is <cbl_save_dir>/<dataset>_cbl_<exp_name> (deterministic, '
                        'so Stage 2 can reference it). Otherwise a timestamp is used.')
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    add_wandb_args(p)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = args.device
    print(args)

    tag = args.exp_name if args.exp_name else f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
    save_dir = os.path.join(cbl_save_dir, f"{args.dataset_name}_cbl_{tag}")
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'args.txt'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    init_wandb(args, run_name=f"stage1_cbl_{tag}")

    transform = ViTBackbone.eval_transform(args.image_size, args.crop_pct)
    train_set = CustomCIFAR10(root=cifar_10_root, transform=transform, train=True, download=True)
    test_set = CustomCIFAR10(root=cifar_10_root, transform=transform, train=False, download=True)
    n_train, n_test = len(train_set), len(test_set)

    # Stage 1: frozen ViT-B/16 + DINO weights (grad_from_block=None -> fully frozen)
    backbone = ViTBackbone(arch='vit_base', patch_size=16, pretrain_path=dino_pretrain_path,
                           grad_from_block=None, device=device)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)
    # DataParallel only the (frozen) extractor — multi-GPU speeds the one-time DINO pass;
    # the CBL then trains on the cached feature tensors (single device, tiny).
    extractor = maybe_data_parallel(backbone)
    train_feats, _, train_uq = extract_features(extractor, train_loader, device, desc="DINO feats [train]")
    test_feats, test_labels, _ = extract_features(extractor, test_loader, device, desc="DINO feats [val]")
    # Full dataset (no subsample) -> torchvision order == uq_idx == annotation idx
    assert torch.equal(train_uq, torch.arange(n_train)), \
        "train uq_idxs are not 0..N-1 in order; annotation alignment would be wrong"

    # Build o_i in memory: count-filter on train, apply the kept concepts to test.
    raw_concepts = load_concepts(concept_set_paths[args.dataset_name])
    print(f"Raw concept vocabulary: {len(raw_concepts)}")
    train_ann = os.path.join(annotation_dir, f"{args.dataset_name}_train")
    test_ann = os.path.join(annotation_dir, f"{args.dataset_name}_val")
    concepts, counts, train_oi = filter_concepts_by_count(
        raw_concepts, train_ann, n_train, args.confidence_threshold)
    test_oi = build_concept_matrix(test_ann, n_test, concepts, args.confidence_threshold,
                                   desc="o_i [val]")
    C = len(concepts)
    print(f"Final concept dim C = {C}")
    save_concepts(concepts, counts, save_dir)

    # train / val split of the (full) train set
    perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(args.seed))
    n_val = int(args.val_split * n_train)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    tr_feats, tr_oi = train_feats[tr_idx], train_oi[tr_idx]
    va_feats, va_oi = train_feats[val_idx], train_oi[val_idx]

    # Shared concept loss (mirrors VLG-CBM get_loss). Counts over full train (>=1 by filter).
    loss_fn = get_cbl_loss(args.cbl_loss_type, C, n_train, counts,
                           cbl_pos_weight=args.cbl_pos_weight,
                           cbl_auto_weight=args.cbl_auto_weight,
                           tp=args.cbl_twoway_tp, device=device)
    cbl = ConceptLayer(in_features=train_feats.shape[1], out_features=C, num_hidden=args.num_hidden)
    cbl = train_cbl(cbl, tr_feats, tr_oi, va_feats, va_oi, loss_fn, args, device)

    # Save only the Stage-1 product consumed by Stage 2: the CBL + the concept vocabulary.
    cbl.save_model(save_dir)
    print(f"Saved CBL + concepts.txt to {save_dir}")

    with open(os.path.join(concept_files_dir, f"{args.dataset_name}_classes.txt")) as f:
        class_names = [c for c in f.read().split("\n") if c.strip()]
    sanity_report(cbl, test_feats, test_labels, test_oi, concepts, class_names, device)
    wandb_log(args, {"stage1/concept_dim_C": C})
    wandb_finish(args)


if __name__ == "__main__":
    main()
