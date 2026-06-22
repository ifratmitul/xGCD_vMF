"""Thin Weights & Biases helpers shared by Stage 1 (CBL) and Stage 2 (xGCD).

All functions are no-ops unless `args.use_wandb` is True, so local runs need no wandb
account and the import stays optional. Credentials come from the WANDB_API_KEY env var
(set in job.yml); project/entity come from argparse (`--wandb_project`, `--wandb_entity`).

Usage:
    run = init_wandb(args, run_name="stage1_cbl_v1")
    wandb_log(args, {"stage1/val_bce": v}, step=epoch)
    wandb_finish(args)
"""
from typing import Optional


def add_wandb_args(parser, default_project="xGCD-vMF",
                   default_entity="ifrat-ikhtear-university-of-south-dakota"):
    """Register the shared --use_wandb / --wandb_project / --wandb_entity flags."""
    parser.add_argument("--use_wandb", action="store_true", default=False,
                        help="Log metrics to Weights & Biases (needs WANDB_API_KEY).")
    parser.add_argument("--wandb_project", type=str, default=default_project)
    parser.add_argument("--wandb_entity", type=str, default=default_entity,
                        help="wandb entity/team; empty string -> personal default account.")
    return parser


def init_wandb(args, run_name: str, config: Optional[dict] = None):
    """Start a wandb run (online). Returns the run, or None if disabled."""
    if not getattr(args, "use_wandb", False):
        return None
    import wandb
    if config is None:
        config = {k: v for k, v in vars(args).items()
                  if isinstance(v, (int, float, str, bool))}
    run = wandb.init(
        entity=(args.wandb_entity or None),
        project=args.wandb_project,
        name=run_name,
        config=config,
    )
    return run


def wandb_log(args, metrics: dict, step: Optional[int] = None):
    """Log a dict of scalars; no-op if wandb is disabled / not initialised."""
    if not getattr(args, "use_wandb", False):
        return
    import wandb
    if wandb.run is not None:
        wandb.log(metrics, step=step)


def wandb_finish(args):
    if not getattr(args, "use_wandb", False):
        return
    import wandb
    if wandb.run is not None:
        wandb.finish()
