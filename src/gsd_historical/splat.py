"""Historical globally whitened Top-M local-linear dictionary.

Vendored from the local gsplat_interp implementation for reproducibility.
Routing and weights are detached. Variances do NOT learn by gradient;
resampling resets variance entries. In the main pre-resampling experiments,
all components retain the same initial global diagonal variance.
Legacy QR and resampling behavior are deliberately preserved.
"""
import torch
import torch.nn as nn


class GaussianSplatDict(nn.Module):
    def __init__(self, d_model: int, n_splats: int, rank: int = 0, top_m: int = 8,
                 tau: float = 0.3, lv_clamp: tuple = (-6.0, 8.0)):
        super().__init__()
        self.d_model = d_model
        self.n_splats = n_splats
        self.rank = rank
        self.top_m = min(top_m, n_splats)
        self.lv_clamp = lv_clamp
        # fixed routing temperature on d-normalized maha (routing is detached;
        # no learnable T -> avoids softening feedback loops)
        self.tau = tau

        self.mu = nn.Parameter(torch.zeros(n_splats, d_model))
        self.lv = nn.Parameter(torch.zeros(n_splats, d_model))
        # per-splat amplitude ("opacity" in 3DGS terms)
        self.log_amp = nn.Parameter(torch.zeros(n_splats))
        if rank > 0:
            self.U = nn.Parameter(torch.zeros(n_splats, d_model, rank))
            self.V = nn.Parameter(torch.zeros(n_splats, d_model, rank))

        self.register_buffer("steps_since_fired", torch.zeros(n_splats))

    # ---- helpers -----------------------------------------------------------
    def _clamped_lv(self):
        return self.lv.clamp(*self.lv_clamp)

    @torch.no_grad()
    def orthonormalize_U_(self):
        if self.rank == 0:
            return
        Q, _ = torch.linalg.qr(self.U.data)
        self.U.data.copy_(Q)

    # ---- encoding ----------------------------------------------------------
    def maha_all(self, x):
        """[B, K] Mahalanobis nll up to constant, via expanded quadratic form."""
        var = torch.exp(self._clamped_lv())                    # [K, d]
        inv_var = var.reciprocal()                             # [K, d]
        c = self.mu * inv_var                                  # [K, d]
        t1 = (x * x) @ inv_var.T                               # [B, K]
        t2 = x @ c.T                                           # [B, K]
        t3 = (self.mu * c).sum(-1)                             # [K]
        t4 = self._clamped_lv().sum(-1)                        # [K]
        return t1 - 2 * t2 + t3 + t4

    def qform_all(self, x):
        """[B, K] squared Mahalanobis form WITHOUT the log-det term
        (always >= 0, so exponential falloffs stay in (0, 1])."""
        var = torch.exp(self._clamped_lv())
        inv_var = var.reciprocal()
        c = self.mu * inv_var
        t1 = (x * x) @ inv_var.T
        t2 = x @ c.T
        t3 = (self.mu * c).sum(-1)
        return t1 - 2 * t2 + t3

    def encode(self, x, return_full: bool = False):
        """Returns dict with selected indices, splat weights, local coords.

        Top-M selection uses the full Gaussian nll (incl. log-det, giving
        proper Bayesian volume correction). Additive splatting weights use
        ONLY the non-negative quadratic form:
            phi_k(x) = exp(-qform_k(x) / (d_model * 2 tau))  in (0, 1]
        Routing is computed under no_grad."""
        B = x.shape[0]
        K, M, r = self.n_splats, self.top_m, self.rank

        with torch.no_grad():
            maha = self.maha_all(x) / self.d_model          # selection
            neg_dist, idx = (-maha).topk(M, dim=-1)         # [B, M]
            qform = self.qform_all(x) / self.d_model        # falloff
            w = torch.exp(-qform.gather(1, idx) / (2 * self.tau))

        out = {"idx": idx, "w": w}
        if r > 0:
            mu_sel = self.mu[idx]                           # [B, M, d]
            diff = x[:, None, :] - mu_sel                   # [B, M, d]
            U_flat = self.U[idx.reshape(-1)]                # [B*M, d, r]
            z = torch.bmm(
                diff.reshape(B * M, 1, diff.shape[-1]),
                U_flat,
            ).reshape(B, M, r)
            out["z"] = z
        if return_full:
            out["maha"] = maha
        return out

    # ---- decoding ----------------------------------------------------------
    def decode_codes(self, idx, w, z=None):
        B, M = idx.shape
        mu_sel = self.mu[idx]                                  # [B, M, d]
        amp = torch.exp(self.log_amp.clamp(-6, 6))[idx]        # [B, M]
        if self.rank > 0 and z is not None:
            V_flat = self.V[idx.reshape(-1)]                   # [B*M, d, r]
            corr = torch.bmm(z.reshape(B * M, 1, self.rank), V_flat.transpose(1, 2))
            local = mu_sel + corr.reshape(B, M, self.d_model)
        else:
            local = mu_sel
        return ((amp[..., None] * w[..., None]) * local).sum(dim=1)   # [B, d]

    def forward(self, x):
        enc = self.encode(x)
        z = enc.get("z", None)
        recon = self.decode_codes(enc["idx"], enc["w"], z)
        return recon, enc

    # ---- stats / maintenance ------------------------------------------------
    @torch.no_grad()
    def update_fired_stats(self, enc):
        # a splat counts as fired if it is any row's top-1 selection
        fired = torch.zeros(self.n_splats, dtype=torch.bool, device=self.mu.device)
        fired[enc["idx"][:, 0]] = True
        self.steps_since_fired += 1
        self.steps_since_fired[fired] = 0

    @torch.no_grad()
    def ema_centers_(self, x, idx, w, alpha=0.1):
        """Mini-batch EM center update: mu_k <- mu_k + alpha * (weighted mean
        of assigned points - mu_k). Replaces gradient descent on centers;
        immune to assignment-churn feedback loops."""
        B, M = idx.shape
        flat_idx = idx.reshape(-1)
        w_flat = w.reshape(-1)
        x_rep = x[:, None, :].expand(B, M, self.d_model).reshape(-1, self.d_model)
        num = torch.zeros(self.n_splats, self.d_model, device=x.device)
        den = torch.zeros(self.n_splats, device=x.device)
        num.index_add_(0, flat_idx, x_rep * w_flat[:, None])
        den.index_add_(0, flat_idx, w_flat)
        touched = den > 1e-6
        mean = num[touched] / den[touched][:, None]
        self.mu.data[touched] = (1 - alpha) * self.mu.data[touched] \
            + alpha * mean

    @torch.no_grad()
    def resample_dead(self, x_batch, dead_threshold_steps=100_000 // 4096):
        dead_mask = self.steps_since_fired > dead_threshold_steps
        n_dead = int(dead_mask.sum().item())
        if n_dead == 0:
            return 0
        with torch.no_grad():
            recon, enc = self.forward(x_batch)
            losses = (recon - x_batch).pow(2).sum(dim=-1)
            probs = losses / losses.sum().clamp_min(1e-8)
            pick = torch.multinomial(probs, n_dead, replacement=True)
            new_mu = x_batch[pick]
            dead_idx = dead_mask.nonzero(as_tuple=True)[0]
            self.mu.data[dead_idx] = new_mu
            batch_var = x_batch.var(dim=0).clamp_min(1e-6)
            noise = torch.exp(torch.randn_like(batch_var) * 0.1)
            self.lv.data[dead_idx] = (batch_var * noise).log()
            if self.rank > 0:
                rand = torch.randn(dead_idx.shape[0], self.d_model, self.rank,
                                   device=x_batch.device)
                Q, _ = torch.linalg.qr(rand)
                self.U.data[dead_idx] = Q
                self.V.data[dead_idx] = 0.0
            self.log_amp.data[dead_idx] = 0.0
            self.steps_since_fired[dead_idx] = 0
        return n_dead


def splat_recon_loss(x, recon):
    mse = (recon - x).pow(2).sum(dim=-1).mean()
    return mse
