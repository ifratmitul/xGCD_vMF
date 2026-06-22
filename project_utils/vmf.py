"""Semi-supervised, fixed-K von Mises-Fisher (vMF) mixture for xGCD Stage 2 E-step.

Replaces GPC's GMM split/merge. The number of components K = K_l + K_n is FIXED (known
class number), so there is no split/merge/class-number estimation. Each component k has a
unit mean direction mu_k in S^{C-1}, a scalar concentration kappa_k, and a weight pi_k:

    p(c_hat) = sum_k pi_k * C_C(kappa_k) * exp(kappa_k * mu_k . c_hat)              (draft Eq. 10)
    C_C(kappa) = kappa^{C/2-1} / [ (2*pi)^{C/2} * I_{C/2-1}(kappa) ]                (draft Eq. 11)

Semi-supervision (draft Eqs. 13-16):
  - KNOWN components (k < K_l) have mu_k fixed to the normalised mean of the labelled
    activations of class k; they are NOT updated by EM.
  - NOVEL components (k >= K_l) have mu_k updated by EM.
  - kappa_k and pi_k are updated for ALL components.
  - In the E-substep a labelled image of known class k is pinned to r_ik = 1 (r_ij=0, j!=k).

Convention: known classes occupy component indices 0..K_l-1 (matching the contiguous GCD
label ids for known classes); novel components are K_l..K-1.

Numerics: responsibilities and assignment use log C_C(kappa). log I_v(kappa) is computed
from the exponentially-scaled Bessel `scipy.special.ive` as log(ive(v,kappa)) + kappa, which
is stable for large kappa / large C. kappa is estimated by the standard closed form
(Banerjee et al. 2005) and clamped for stability.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import ive

_TINY = 1e-12


def log_vmf_norm_const(kappa: torch.Tensor, dim: int) -> torch.Tensor:
    """log C_C(kappa) for a 1-D tensor of concentrations (dim = C)."""
    v = dim / 2.0 - 1.0
    k = kappa.detach().cpu().double().clamp(min=_TINY).numpy()
    # log I_v(k) = log(ive(v, k)) + k   (ive(v,k) = I_v(k) * exp(-k), stable for large k)
    log_iv = np.log(ive(v, k) + _TINY) + k
    log_c = v * np.log(k) - (dim / 2.0) * np.log(2.0 * np.pi) - log_iv
    return torch.from_numpy(log_c).to(kappa.device, dtype=kappa.dtype)


def estimate_kappa(rbar: torch.Tensor, dim: int, kappa_max: float = 1e5) -> torch.Tensor:
    """Closed-form kappa from mean resultant length R-bar (Banerjee 2005, draft Eq. 16)."""
    rbar = rbar.clamp(min=_TINY, max=1.0 - 1e-5)
    kappa = rbar * (dim - rbar ** 2) / (1.0 - rbar ** 2)
    return kappa.clamp(min=_TINY, max=kappa_max)


def compute_known_means(acts, labels, mask_lab, K_l):
    """Normalised mean direction of labelled activations per known class (draft Eqs. 12/13)."""
    C = acts.shape[1]
    known_mu = torch.zeros(K_l, C, device=acts.device, dtype=acts.dtype)
    for k in range(K_l):
        sel = mask_lab & (labels == k)
        if sel.any():
            known_mu[k] = acts[sel].mean(dim=0)
        else:
            known_mu[k] = acts[torch.randint(len(acts), (1,))].squeeze(0)
    return F.normalize(known_mu, dim=1)


def _init_novel_means(acts, mask_lab, K_n, known_mu=None, method="kmeans++", generator=None):
    """Initialise the K_n novel directions from unlabelled activations.

    'random'   -> K_n random unlabelled activations (draft Algorithm 1, l.10).
    'kmeans++' -> spherical k-means++ seeding (D^2 = 1 - cosine) that spreads novel seeds
                  apart AND away from the fixed known prototypes; far more robust than random
                  while keeping the draft's "init has negligible effect" property.
    """
    unlab = F.normalize(acts[~mask_lab], dim=1)
    if method == "random" or known_mu is None:
        pick = torch.randperm(len(unlab), generator=generator)[:K_n]
        return unlab[pick].clone()

    centers = known_mu.clone()                                  # avoid known directions too
    cos = (unlab @ centers.t()).max(dim=1).values
    probs = (1.0 - cos).clamp(min=0) ** 2
    chosen = []
    for _ in range(K_n):
        if probs.sum() <= 0:
            i = int(torch.randint(len(unlab), (1,), generator=generator))
        else:
            i = int(torch.multinomial(probs, 1, generator=generator))
        seed = unlab[i:i + 1].clone()
        chosen.append(seed)
        centers = torch.cat([centers, seed], dim=0)
        cos = (unlab @ centers.t()).max(dim=1).values
        probs = (1.0 - cos).clamp(min=0) ** 2
    return torch.cat(chosen, dim=0)


def e_step(acts, labels, mask_lab, mu, kappa, pi):
    """Soft responsibilities r [N, K] with labelled-known pinning (draft Eq. 15)."""
    C = acts.shape[1]
    K = mu.shape[0]
    log_c = log_vmf_norm_const(kappa, C)                       # [K]
    # log p(c|k) + log pi_k = kappa_k (mu_k . c) + log C_C(kappa_k) + log pi_k
    logits = kappa.unsqueeze(0) * (acts @ mu.t()) \
        + log_c.unsqueeze(0) + torch.log(pi.clamp(min=_TINY)).unsqueeze(0)   # [N, K]
    r = torch.softmax(logits, dim=1)
    if mask_lab.any():                                          # pin labelled known images
        r[mask_lab] = F.one_hot(labels[mask_lab].long(), num_classes=K).to(r.dtype)
    return r


def log_likelihood(acts, mu, kappa, pi):
    """Total mixture log-likelihood sum_i log sum_k pi_k f_vMF(c_i|mu_k,kappa_k).

    Same logits as `e_step` (before label-pinning); used to track EM convergence and to
    catch non-finite values (a sign of kappa blow-up or a degenerate Bessel term)."""
    C = acts.shape[1]
    log_c = log_vmf_norm_const(kappa, C)
    logits = kappa.unsqueeze(0) * (acts @ mu.t()) \
        + log_c.unsqueeze(0) + torch.log(pi.clamp(min=_TINY)).unsqueeze(0)
    return float(torch.logsumexp(logits, dim=1).sum())


def m_step(acts, r, K_l, known_mu, kappa_max=1e5):
    """Closed-form vMF M-step (draft Eq. 16). Known mu held fixed; novel mu updated."""
    C = acts.shape[1]
    N = acts.shape[0]
    Nk = r.sum(dim=0)                                           # [K]
    pi = Nk / N
    rk = r.t() @ acts                                          # [K, C] weighted resultant
    rk_norm = rk.norm(dim=1)                                   # [K]
    mu = rk / rk_norm.clamp(min=_TINY).unsqueeze(1)
    mu[:K_l] = known_mu                                         # fix known directions
    mu = F.normalize(mu, dim=1)
    rbar = rk_norm / Nk.clamp(min=_TINY)
    kappa = estimate_kappa(rbar, C, kappa_max)
    return mu, kappa, pi


def fit(acts, labels, mask_lab, K_l, K_n, n_iters=10, init_kappa=10.0,
        kappa_max=1e5, novel_init="kmeans++", generator=None):
    """Fit the semi-supervised vMF mixture (draft Eq. 14).

    Args:
        acts:     [N, C] L2-normalised concept activations c_hat.
        labels:   [N] long; for labelled images the (contiguous) known-class id in 0..K_l-1.
        mask_lab: [N] bool; True for labelled images.
        K_l, K_n: number of known / novel components (K = K_l + K_n fixed).
    Returns:
        dict with mu [K,C], kappa [K], pi [K], resp [N,K], assign [N].
    """
    acts = F.normalize(acts, dim=1)
    K = K_l + K_n
    known_mu = compute_known_means(acts, labels, mask_lab, K_l)
    novel_mu = _init_novel_means(acts, mask_lab, K_n, known_mu=known_mu,
                                 method=novel_init, generator=generator)
    mu = torch.cat([known_mu, novel_mu], dim=0)
    kappa = torch.full((K,), float(init_kappa), device=acts.device, dtype=acts.dtype)
    pi = torch.full((K,), 1.0 / K, device=acts.device, dtype=acts.dtype)

    r = None
    loglik_trace = []
    for _ in range(n_iters):
        r = e_step(acts, labels, mask_lab, mu, kappa, pi)
        mu, kappa, pi = m_step(acts, r, K_l, known_mu, kappa_max)
        loglik_trace.append(log_likelihood(acts, mu, kappa, pi))

    r = e_step(acts, labels, mask_lab, mu, kappa, pi)
    assign = r.argmax(dim=1)
    if mask_lab.any():
        assign[mask_lab] = labels[mask_lab].long()

    # final per-component stats for diagnostics (no extra forward pass)
    Nk = r.sum(dim=0)
    rk_norm = (r.t() @ acts).norm(dim=1)
    rbar = rk_norm / Nk.clamp(min=_TINY)
    return {"mu": mu, "kappa": kappa, "pi": pi, "resp": r, "assign": assign,
            "Nk": Nk, "rbar": rbar, "loglik_trace": loglik_trace}


@torch.no_grad()
def diagnostics(fit_result, K_l):
    """Scalar health metrics for one fitted mixture — built to expose the failure modes
    of this E-step: kappa blow-up, cluster/component collapse, empty novel components,
    prototype merging, non-finite likelihood. Returns a flat {name: float} dict.

    Keyed so known (0..K_l-1) and novel (K_l..K-1) components are tracked separately,
    because they fail differently: known mus are pinned (only kappa/pi move), novel mus
    are EM-fit and are the ones that collapse or go empty."""
    mu, kappa, pi = fit_result["mu"], fit_result["kappa"], fit_result["pi"]
    resp, assign = fit_result["resp"], fit_result["assign"]
    Nk, rbar = fit_result["Nk"], fit_result["rbar"]
    trace = fit_result["loglik_trace"]
    K = mu.shape[0]

    # hard-assignment occupancy
    sizes = torch.bincount(assign, minlength=K).float()
    # prototype separation: max/mean off-diagonal cosine (→1 means two prototypes merged)
    cos = mu @ mu.t()
    off = cos - torch.eye(K, device=cos.device) * 2.0
    # soft-assignment confidence: per-sample responsibility entropy (low = confident)
    ent = -(resp.clamp(min=_TINY) * resp.clamp(min=_TINY).log()).sum(dim=1)

    def _f(x):
        return float(x)

    d = {
        # concentration kappa (clamped at kappa_max in estimate_kappa; watch the max)
        "vmf/kappa_min": _f(kappa.min()), "vmf/kappa_max": _f(kappa.max()),
        "vmf/kappa_mean": _f(kappa.mean()),
        "vmf/kappa_known_mean": _f(kappa[:K_l].mean()),
        "vmf/kappa_novel_mean": _f(kappa[K_l:].mean()) if K > K_l else 0.0,
        # mean resultant length R-bar drives kappa; R-bar→1 ⇒ kappa explodes
        "vmf/rbar_max": _f(rbar.max()), "vmf/rbar_mean": _f(rbar.mean()),
        # mixing weights / balance
        "vmf/pi_min": _f(pi.min()), "vmf/pi_max": _f(pi.max()),
        "vmf/pi_entropy": _f(-(pi.clamp(min=_TINY) * pi.clamp(min=_TINY).log()).sum()),
        # component occupancy (empty = collapsed/dead component)
        "vmf/empty_components": _f((Nk < 0.5).sum()),
        "vmf/empty_novel_components": _f((Nk[K_l:] < 0.5).sum()) if K > K_l else 0.0,
        "vmf/cluster_size_min": _f(sizes.min()), "vmf/cluster_size_max": _f(sizes.max()),
        # prototype collapse detector
        "vmf/proto_offdiag_cos_max": _f(off.max()), "vmf/proto_offdiag_cos_mean": _f(cos.mean()),
        # soft-assignment confidence
        "vmf/resp_entropy_mean": _f(ent.mean()),
        # EM convergence / numeric health
        "vmf/loglik_final": trace[-1] if trace else 0.0,
        "vmf/loglik_delta": (trace[-1] - trace[0]) if len(trace) > 1 else 0.0,
        "vmf/loglik_finite": 1.0 if (trace and np.isfinite(trace[-1])) else 0.0,
        "vmf/kappa_finite": 1.0 if bool(torch.isfinite(kappa).all()) else 0.0,
        "vmf/mu_finite": 1.0 if bool(torch.isfinite(mu).all()) else 0.0,
    }
    return d


@torch.no_grad()
def assign(acts, mu, kappa, pi):
    """Hard assignment by max responsibility (draft Eq. 19). For inference on new data."""
    acts = F.normalize(acts, dim=1)
    r = e_step(acts, torch.zeros(len(acts), dtype=torch.long, device=acts.device),
               torch.zeros(len(acts), dtype=torch.bool, device=acts.device), mu, kappa, pi)
    return r.argmax(dim=1), r
