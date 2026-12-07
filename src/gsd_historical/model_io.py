"""Shared loading/reconstruction utilities for SAE and GSD checkpoints."""
import numpy as np
import torch

try:
    from .sae import SAE
    from .splat import GaussianSplatDict
except ImportError:  # historical CLI imports this file as a top-level module
    from sae import SAE
    from splat import GaussianSplatDict


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt["model_type"] == "sae":
        model = SAE(ckpt["d_model"], ckpt["d_hidden"], topk=ckpt["topk"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
    else:
        model = GaussianSplatDict(ckpt["d_model"], ckpt["n_splats"],
                                  rank=ckpt["rank"], top_m=ckpt["top_m"],
                                  tau=ckpt.get("tau", 0.3)).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        # NOTE: do NOT re-orthonormalize U here - checkpoints store U/V
        # jointly trained with whatever orthonormality drift existed at save
        # time; renormalizing would silently change the decode path.
    return model, ckpt


@torch.no_grad()
def reconstruct(model, acts_scaled):
    """acts_scaled: [B, d] already multiplied by training scale. Returns recon."""
    if isinstance(model, SAE):
        recon, _ = model(acts_scaled)
        return recon
    recon, _ = model(acts_scaled)
    return recon


def n_params(model):
    if isinstance(model, SAE):
        enc = model.W_enc.numel() + model.b_enc.numel()
        dec = model.W_dec.numel() + model.b_dec.numel()
        return enc + dec
    p = sum(q.numel() for q in [model.mu, model.lv]) + 1
    if model.rank > 0:
        p += model.U.numel() + model.V.numel()
    return p


def code_budget(model):
    """Floats+indices transmitted per token (rough rate-distortion cost)."""
    if isinstance(model, SAE):
        k = model.topk if model.topk > 0 else None
        return {"indices": k, "floats": k}
    m = model.top_m
    return {"indices": m, "floats": m * (1 + model.rank)}
