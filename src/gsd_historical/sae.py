"""
Sparse Autoencoder for mechanistic interpretability.

Implements:
- Vanilla ReLU + L1 SAE (original "Towards Monosemanticity" recipe)
- TopK SAE variant (Gao et al. 2024) — set topk > 0 to use it, which
  disables the L1 penalty entirely (topk sparsity replaces it).

Key details that matter for training stability:
- decoder columns are re-normalized to unit norm after every step, so the
  model can't cheat the L1 penalty by shrinking W_dec and inflating acts
- b_dec is subtracted before encoding and added back after decoding
  (standard "pre-encoder bias" trick — centers the data for the encoder)
"""
import torch
import torch.nn as nn


class SAE(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, topk: int = 0):
        """
        d_model: dimension of the activations being modeled (e.g. 768 for GPT-2 small)
        d_hidden: dictionary size (typically 8x-32x d_model)
        topk: if > 0, use TopK activation instead of ReLU+L1 sparsity
        """
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.topk = topk

        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.W_enc = nn.Parameter(
            nn.init.kaiming_uniform_(torch.empty(d_model, d_hidden))
        )
        self.b_enc = nn.Parameter(torch.zeros(d_hidden))
        # initialize decoder as transpose of encoder, then normalize columns
        self.W_dec = nn.Parameter(self.W_enc.data.T.clone())
        self.normalize_decoder_()

        # tracks how long it's been since each feature last fired, for
        # dead-neuron resampling
        self.register_buffer("steps_since_fired", torch.zeros(d_hidden))

    @torch.no_grad()
    def normalize_decoder_(self):
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def encode(self, x):
        x_cent = x - self.b_dec
        pre_acts = x_cent @ self.W_enc + self.b_enc

        if self.topk > 0:
            # keep only the top-k activations per example, zero the rest
            acts = torch.relu(pre_acts)
            topk_vals, topk_idx = acts.topk(self.topk, dim=-1)
            sparse_acts = torch.zeros_like(acts)
            sparse_acts.scatter_(-1, topk_idx, topk_vals)
            return sparse_acts
        else:
            return torch.relu(pre_acts)

    def decode(self, acts):
        return acts @ self.W_dec + self.b_dec

    def forward(self, x):
        acts = self.encode(x)
        recon = self.decode(acts)
        return recon, acts

    @torch.no_grad()
    def update_fired_stats(self, acts):
        fired = (acts > 0).any(dim=0)
        self.steps_since_fired += 1
        self.steps_since_fired[fired] = 0

    @torch.no_grad()
    def resample_dead_neurons(self, x_batch, dead_threshold_steps=1_000_000 // 4096):
        """
        Re-initialize features that haven't fired in a while, using
        under-reconstructed input examples as the new decoder directions.
        This is the trick from Anthropic's original post — without it,
        a large fraction of features die permanently during training.
        """
        dead_mask = self.steps_since_fired > dead_threshold_steps
        n_dead = int(dead_mask.sum().item())
        if n_dead == 0:
            return 0

        recon, _ = self.forward(x_batch)
        losses = (recon - x_batch).pow(2).sum(dim=-1)
        # sample examples weighted toward the worst-reconstructed ones
        probs = losses / losses.sum().clamp_min(1e-8)
        idx = torch.multinomial(probs, n_dead, replacement=True)
        new_directions = x_batch[idx] - self.b_dec  # center like the encoder does
        new_directions = new_directions / new_directions.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        dead_idx = dead_mask.nonzero(as_tuple=True)[0]
        self.W_dec.data[dead_idx] = new_directions
        self.W_enc.data[:, dead_idx] = new_directions.T * 0.2  # small encoder norm to start
        self.b_enc.data[dead_idx] = 0.0
        self.steps_since_fired[dead_idx] = 0
        return n_dead


def sae_loss(x, recon, acts, l1_coeff, use_l1=True):
    mse = (recon - x).pow(2).sum(dim=-1).mean()
    if use_l1:
        l1 = acts.abs().sum(dim=-1).mean()
        loss = mse + l1_coeff * l1
    else:
        l1 = torch.tensor(0.0, device=x.device)
        loss = mse
    l0 = (acts > 0).float().sum(dim=-1).mean()
    return loss, mse, l1, l0
