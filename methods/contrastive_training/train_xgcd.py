"""xGCD Stage 2: Generalized Category Discovery in concept space.

GPC's EM-like loop, reframed so everything happens in the interpretable concept space:
  image -> ViTBackbone(grad_from_block=11) -> 768 -> CBL -> C logits
      -> sigmoid c_i  (explanations / L_fidelity)
      -> L2-normalize c_hat in S^{C-1}  (clustering, L_CL, L_PCL)

Each epoch:
  E-step: extract concept activations for all train images, fit the semi-supervised
          fixed-K vMF mixture (project_utils.vmf) -> prototypes mu_k, kappa_k, pi_k and
          a hard assignment for every image (labelled known images pinned to their class).
  M-step: train the last ViT block + CBL with
          L = L_CL + lambda(t) * L_PCL + alpha * L_fidelity            (draft Eq. 21)
          L_CL  = InfoNCE on c_hat (two views)                         (Eq. 17)
          L_PCL = prototypical CE, anchors = vMF mu, target = assignment(Eq. 18)
          L_fidelity = alpha * BCE(CBL logits, o_i)                    (Eq. 8)

K = K_l + K_n is fixed (known class number); no split/merge/class-number estimation.

Run:
    python -m methods.contrastive_training.train_xgcd --dataset_name cifar10 \
        --cbl_dir /data/GPC/cbl_outputs/cifar10_cbl_XXXX
"""
import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader

from models.backbone import ViTBackbone
from models.cbl import ConceptLayer, ConceptModel
from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits
from data.concept_annotations import read_concepts, build_concept_matrix

from project_utils import vmf
from project_utils.diagnostics import concept_health, grad_norm
from project_utils.gpu_utils import maybe_data_parallel
from project_utils.feature_utils import extract_features
from project_utils.concept_loss import get_cbl_loss
from project_utils.loss_utils import info_nce_logits, ContrastiveLearningViewGenerator
from project_utils.cluster_and_log_utils import log_accs_from_preds
from project_utils.general_utils import init_experiment, get_mean_lr, str2bool, accuracy
from project_utils.wandb_utils import add_wandb_args, init_wandb, wandb_log, wandb_finish
from project_utils.cluster_utils import AverageMeter
from config import dino_pretrain_path, annotation_dir


# --------------------------------------------------------------------------- #
# Concept activations
# --------------------------------------------------------------------------- #
def concept_model(model, normalize=True):
    """Callable image-batch -> concept representation (normalized c_hat or sigmoid c).

    `model` is the ConceptModel (or its DataParallel wrapper) returning concept logits;
    sigmoid + L2-normalisation run on the gathered output, on the primary device."""
    def f(x):
        c = torch.sigmoid(model(x))
        return F.normalize(c, dim=1) if normalize else c
    return f


@torch.no_grad()
def get_concept_activations(model, loader, device, desc):
    """Normalized concept activations c_hat for a whole loader (eval mode)."""
    model.eval()
    feats, labels, uq = extract_features(concept_model(model, normalize=True),
                                         loader, device, normalize=False, desc=desc)
    return feats, labels, uq


# --------------------------------------------------------------------------- #
# E-step: fit the semi-supervised vMF mixture
# --------------------------------------------------------------------------- #
def e_step(model, pcl_loader, K_l, K_n, n_full, args, device, generator):
    """Fit the vMF mixture on all train concept activations.

    Returns mu/kappa/pi and `assign_by_uq`: a tensor indexed by ORIGINAL uq_idx giving each
    image's cluster (labelled-known images pinned to their class). The O(B) lookup replaces
    GPC's O(B*N) per-batch index remap.
    """
    acts, plabels, all_uq = get_concept_activations(model, pcl_loader, device, "E-step acts")
    labeled_length = len(pcl_loader.dataset.labelled_dataset)
    mask_lab = torch.arange(len(acts)) < labeled_length

    fit = vmf.fit(acts.to(device), plabels.to(device), mask_lab.to(device),
                  K_l, K_n, n_iters=args.vmf_iters, init_kappa=args.init_kappa,
                  novel_init=args.novel_init, generator=generator)
    mu, kappa, pi, assign = fit["mu"], fit["kappa"], fit["pi"], fit["assign"]
    diag = vmf.diagnostics(fit, K_l)

    # how many unlabelled images landed in each NOVEL component (population balance)
    novel_assign = assign[~mask_lab.to(device)]
    novel_pop = torch.bincount(novel_assign, minlength=K_l + K_n)[K_l:].float()
    diag["vmf/novel_pop_min"] = float(novel_pop.min())
    diag["vmf/novel_pop_max"] = float(novel_pop.max())

    assign_by_uq = torch.full((n_full,), -1, dtype=torch.long, device=device)
    assign_by_uq[all_uq.to(device)] = assign.to(device)
    return F.normalize(mu, dim=1), kappa, pi, assign_by_uq, diag


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(model, backbone, cbl, train_loader, test_loader, pcl_loader, oi_matrix, K_l, K_n, args):
    """`model` = ConceptModel (maybe DataParallel) used for all forward passes; `backbone`
    and `cbl` are the raw sub-modules, used for the dual-LR optimizer, grad-norms and
    checkpointing (their params are shared with `model`, with or without the DP wrapper)."""
    device = args.device
    K = K_l + K_n

    # dual-LR optimizer: ViT last block (lr) + CBL (cbl_lr)  (draft Eq. 7)
    bb_params = [p for p in backbone.parameters() if p.requires_grad]
    optimizer = SGD([
        {"params": bb_params, "lr": args.lr},
        {"params": cbl.parameters(), "lr": args.cbl_lr},
    ], momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)

    bce_loss = get_cbl_loss("bce", oi_matrix.shape[1], oi_matrix.shape[0],
                            oi_matrix.sum(0).long().tolist(), cbl_pos_weight=args.cbl_pos_weight,
                            cbl_auto_weight=args.cbl_auto_weight, device=device)
    ce = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(args.seed)

    n_full = oi_matrix.shape[0]
    best_all = 0.0
    for epoch in range(args.epochs):
        # ---------------- E-step ----------------
        mu, kappa, pi, assign_by_uq, vmf_diag = e_step(
            model, pcl_loader, K_l, K_n, n_full, args, device, generator)

        lambda_t = min(1.0, epoch / max(1, args.warmup_epochs))   # PCL warmup (Eq. 20)

        # ---------------- M-step ----------------
        model.train()
        loss_rec, cl_rec, pcl_rec, fid_rec = (AverageMeter() for _ in range(4))
        proto_acc_rec = AverageMeter()
        bb_gn_rec, cbl_gn_rec = AverageMeter(), AverageMeter()
        health_recs = {}
        for images, class_labels, uq_idxs, mask_lab in train_loader:
            images = torch.cat(images, dim=0).to(device)          # [2B, ...]
            logits_all = model(images)                            # [2B, C] (DataParallel-gathered)
            probs_all = torch.sigmoid(logits_all)
            chat_all = F.normalize(probs_all, dim=1)

            # L_CL : InfoNCE on concept activations (Eq. 17)
            cl_logits, cl_labels = info_nce_logits(chat_all, args, device=device)
            loss_cl = ce(cl_logits, cl_labels)

            # L_PCL : prototypical CE, anchors = vMF mu, target = E-step assignment (Eq. 18)
            q, k = chat_all.chunk(2)
            target = assign_by_uq[uq_idxs.to(device)]             # [B] assigned cluster per image
            logits_q = (q @ mu.t()) / args.proto_temperature      # [B, K] cosine / tau
            logits_k = (k @ mu.t()) / args.proto_temperature
            loss_pcl = 0.5 * ce(logits_q, target) + 0.5 * ce(logits_k, target)
            proto_acc_rec.update(accuracy(logits_q, target)[0].item(), q.size(0))

            # L_fidelity : BCE(CBL logits, o_i) tiled over the two views (Eq. 8)
            oi = oi_matrix[uq_idxs].to(device)
            loss_fid = bce_loss(logits_all, torch.cat([oi, oi], dim=0))

            loss = loss_cl + lambda_t * loss_pcl + args.alpha * loss_fid

            # fail-fast: stop on a non-finite loss so the cause is found, not trained through
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"[Stage2 epoch {epoch}] non-finite loss "
                    f"(CL={loss_cl.item()}, PCL={loss_pcl.item()}, fid={loss_fid.item()}); "
                    f"kappa[{vmf_diag['vmf/kappa_min']:.1f},{vmf_diag['vmf/kappa_max']:.1f}], "
                    f"rbar_max={vmf_diag['vmf/rbar_max']:.3f}, "
                    f"proto_cos_max={vmf_diag['vmf/proto_offdiag_cos_max']:.3f} — "
                    f"investigate (kappa blow-up / prototype collapse / inputs).")

            optimizer.zero_grad(); loss.backward()
            bb_gn_rec.update(grad_norm(bb_params))
            cbl_gn_rec.update(grad_norm(list(cbl.parameters())))
            optimizer.step()

            loss_rec.update(loss.item(), class_labels.size(0))
            cl_rec.update(loss_cl.item()); pcl_rec.update(loss_pcl.item()); fid_rec.update(loss_fid.item())
            for kk, vv in concept_health(probs_all.detach()).items():
                health_recs.setdefault(kk, AverageMeter()).update(vv)

        scheduler.step()
        args.logger.info(
            f"Epoch {epoch} | loss {loss_rec.avg:.4f} | CL {cl_rec.avg:.4f} | "
            f"PCL {pcl_rec.avg:.4f} (lambda {lambda_t:.2f}) | fid {fid_rec.avg:.4f} | "
            f"proto_acc {proto_acc_rec.avg:.3f} | "
            f"kappa[{vmf_diag['vmf/kappa_min']:.0f},{vmf_diag['vmf/kappa_max']:.0f}] "
            f"empty_novel={vmf_diag['vmf/empty_novel_components']:.0f} "
            f"proto_cos_max={vmf_diag['vmf/proto_offdiag_cos_max']:.2f} "
            f"gn[bb={bb_gn_rec.avg:.2f},cbl={cbl_gn_rec.avg:.2f}]")

        # ---------------- Eval ----------------
        all_acc, old_acc, new_acc = evaluate(model, test_loader, mu, kappa, pi, args, epoch)
        args.logger.info(f"Test ACC: All {all_acc:.4f} | Old {old_acc:.4f} | New {new_acc:.4f}")
        args.writer.add_scalar("Loss", loss_rec.avg, epoch)
        args.writer.add_scalars("Test_ACC", {"All": all_acc, "Old": old_acc, "New": new_acc}, epoch)
        args.writer.add_scalar("LR", get_mean_lr(optimizer), epoch)
        log_dict = {
            "train/loss": loss_rec.avg, "train/CL": cl_rec.avg, "train/PCL": pcl_rec.avg,
            "train/fidelity": fid_rec.avg, "train/lambda": lambda_t,
            "train/proto_acc": proto_acc_rec.avg, "train/lr": get_mean_lr(optimizer),
            "train/grad_norm_backbone": bb_gn_rec.avg, "train/grad_norm_cbl": cbl_gn_rec.avg,
            "test/acc_all": all_acc, "test/acc_old": old_acc, "test/acc_new": new_acc,
        }
        log_dict.update(vmf_diag)
        log_dict.update({kk: m.avg for kk, m in health_recs.items()})
        wandb_log(args, log_dict, step=epoch)

        torch.save({"backbone": backbone.state_dict(), "cbl": cbl.state_dict()}, args.model_path)
        if all_acc > best_all:
            best_all = all_acc
            torch.save({"backbone": backbone.state_dict(), "cbl": cbl.state_dict(),
                        "mu": mu, "kappa": kappa, "pi": pi}, args.model_path[:-3] + "_best.pt")
            args.logger.info(f"New best All ACC {best_all:.4f} -> saved")


@torch.no_grad()
def evaluate(model, test_loader, mu, kappa, pi, args, epoch):
    acts, labels, _ = get_concept_activations(model, test_loader, args.device, "Eval acts")
    preds, _ = vmf.assign(acts.to(args.device), mu, kappa, pi)
    preds = preds.cpu().numpy()
    labels = labels.numpy()
    mask = np.isin(labels, np.array(list(args.train_classes)))
    all_acc, old_acc, new_acc = log_accs_from_preds(
        y_true=labels, y_pred=preds, mask=mask, eval_funcs=args.eval_funcs,
        save_name="Test ACC", T=epoch, writer=args.writer, args=args)
    return all_acc, old_acc, new_acc


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="xGCD Stage 2: GCD in concept space")
    p.add_argument("--dataset_name", type=str, default="cifar10", choices=["cifar10"])
    p.add_argument("--cbl_dir", type=str, required=True, help="Stage-1 output dir (cbl.pt, concepts.txt)")
    p.add_argument("--prop_train_labels", type=float, default=0.5)
    p.add_argument("--use_ssb_splits", type=str2bool, default=False)
    # backbone / training
    p.add_argument("--grad_from_block", type=int, default=11)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.1, help="ViT last-block LR (eta_ViT)")
    p.add_argument("--cbl_lr", type=float, default=1e-3, help="CBL LR (eta_CBL)")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-5)
    # losses
    p.add_argument("--alpha", type=float, default=0.1, help="concept-fidelity weight")
    p.add_argument("--warmup_epochs", type=int, default=20, help="PCL warmup length T")
    p.add_argument("--temperature", type=float, default=1.0, help="InfoNCE temperature")
    p.add_argument("--proto_temperature", type=float, default=0.1, help="PCL temperature tau")
    p.add_argument("--n_views", type=int, default=2)
    p.add_argument("--cbl_pos_weight", type=float, default=1.0)
    p.add_argument("--cbl_auto_weight", type=str2bool, default=True)
    # vMF
    p.add_argument("--vmf_iters", type=int, default=10)
    p.add_argument("--init_kappa", type=float, default=10.0)
    p.add_argument("--novel_init", type=str, default="kmeans++", choices=["kmeans++", "random"])
    # concepts
    p.add_argument("--confidence_threshold", type=float, default=0.10)
    # misc
    p.add_argument("--eval_funcs", nargs="+", default=["v2"])
    p.add_argument("--transform", type=str, default="imagenet")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exp_name", type=str, default="xgcd")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    add_wandb_args(p)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    args = get_class_splits(args)
    args.image_size = 224                       # ViT input (overrides cifar 32)
    args.interpolation, args.crop_pct = 3, 0.875
    args.use_strong_aug = False
    # K = K_l + K_n is fixed (known class number). Derived from the class splits, not estimated.
    K_l = len(args.train_classes)
    K = len(set(args.train_classes) | set(args.unlabeled_classes))
    K_n = K - K_l
    init_experiment(args, runner_name=["xgcd"])
    args.num_labeled_classes = K_l
    init_wandb(args, run_name=args.exp_name)

    # ---- backbone (last block trainable) + Stage-1 CBL (trainable, low LR) ----
    backbone = ViTBackbone("vit_base", 16, pretrain_path=dino_pretrain_path,
                           grad_from_block=args.grad_from_block, device=args.device)
    cbl = ConceptLayer.from_pretrained(args.cbl_dir, device=args.device)
    concepts = read_concepts(args.cbl_dir)
    assert cbl.out_features == len(concepts), \
        f"CBL out_features {cbl.out_features} != #concepts {len(concepts)}"
    args.logger.info(f"Loaded CBL (C={len(concepts)}); K_l={K_l}, K_n={K_n}, K={K}")

    # combined backbone+CBL forward, auto-wrapped in DataParallel when >1 GPU is visible.
    # `backbone`/`cbl` keep their identity (shared params) for the dual-LR optimizer + saving.
    model = maybe_data_parallel(ConceptModel(backbone, cbl), args.logger)

    # ---- data ----
    train_tf, test_tf = get_transform(args.transform, image_size=args.image_size, args=args)
    train_tf = ContrastiveLearningViewGenerator(base_transform=train_tf, n_views=args.n_views)
    pcl_tf, _ = get_transform("weak", image_size=args.image_size, args=args)

    train_dataset, test_dataset, unlabelled_train_test, _ = get_datasets(
        args.dataset_name, train_tf, test_tf, args)
    pcl_dataset, _, _, _ = get_datasets(args.dataset_name, pcl_tf, test_tf, args)

    # balanced labelled/unlabelled sampling (as in GPC)
    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    weights = [1 if i < label_len else label_len / unlabelled_len for i in range(len(train_dataset))]
    sampler = torch.utils.data.WeightedRandomSampler(torch.DoubleTensor(weights), num_samples=len(train_dataset))
    train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size,
                              sampler=sampler, shuffle=False, drop_last=True)
    test_loader = DataLoader(test_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False)
    pcl_loader = DataLoader(pcl_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False)

    # ---- o_i over Stage-1 concepts, keyed by uq_idx (full train set) ----
    n_full_train = len(train_dataset.labelled_dataset) + len(train_dataset.unlabelled_dataset)
    train_ann = os.path.join(annotation_dir, f"{args.dataset_name}_train")
    oi_matrix = build_concept_matrix(train_ann, n_full_train, concepts,
                                     args.confidence_threshold, desc="o_i [train]")
    args.logger.info(f"o_i matrix: {tuple(oi_matrix.shape)}")

    train(model, backbone, cbl, train_loader, test_loader, pcl_loader, oi_matrix, K_l, K_n, args)
    wandb_finish(args)


if __name__ == "__main__":
    main()
