"""Universal Fast-Weight Memory (UFWM v2) Core Kernels.

Combines three complementary test-time fast-weight memory paradigms:
1. Multi-Head MIRAS + Gated DeltaNet-2 Linear Associative Fast Weights:
   - Decoupled channel-wise key-erase gate ``e_t in (0, 1)^{H x d_k}`` and value-write
     gate ``b_t in (0, 1)^{H x d_v}``.
   - Surprise-momentum state ``S_t = eta_t * S_{t-1} - theta_t * (b_t * err_t) @ k_t^T``.
   - Chunkwise parallel WY solver ``chunk_wy_gated_delta`` matching sequential step-by-step
     recurrence to floating-point precision while enabling batched sequence pretraining/replay.
2. Titans / TTT-MLP Nonlinear Fast-Weight Subnetwork:
   - Two-layer SiLU fast-weight MLP ``f_W(k) = W_2 SiLU(W_1 k + b_1)`` updated online via
     exact closed-form analytical gradients (zero autograd graph overhead during inference).
3. Neuromodulated Hybrid Universal Router:
   - Soft-routes between linear multi-head exact recall and nonlinear MLP relational recall,
     conditioned on Dopamine (write commitment), Acetylcholine (surprise learning rate), and
     Astrocytic Ca2+ (momentum retention), with strict ``adapt=False`` query invariance and
     validated atomic state serialization.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .spec import UFWM_SPEC_SCHEMA, UFWMSpecV1

UFWM_STATE_SCHEMA = 'UFWMStateV2'
_UFWM_SEED_OFFSET = 61_909


def chunk_wy_gated_delta(
    keys: torch.Tensor,
    values: torch.Tensor,
    betas: torch.Tensor,
    gammas: torch.Tensor,
    m0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Parallel WY representation for Gated Delta-Rule fast-weight updates over a chunk of length T.

    Recurrent definition for t = 0 .. T-1:
        y_t = M_t @ k_t                         (pre-update associative read)
        M_{t+1} = gamma_t * M_t - beta_t * (gamma_t * M_t @ k_t - v_t) @ k_t^T
                = gamma_t * M_t @ (I - beta_t k_t k_t^T) + beta_t v_t k_t^T

    Using the compact WY / unit-lower-triangular representation:
        (I + L) U = V_beta,   (I + L) W = K_gamma_beta
    where for i > j:
        Gamma_{i,j} = prod_{s=j+1}^{i} gamma_s
        L_{i,j} = beta_i * Gamma_{i,j} * (k_i^T k_j)

    Args:
        keys: [T, d_k] (typically L2-normalized per step)
        values: [T, d_v]
        betas: [T] scalar write/delta step sizes in [0, 2)
        gammas: [T] scalar retention decays in (0, 1]
        m0: optional initial fast-weight matrix [d_v, d_k]

    Returns:
        reads: [T, d_v] pre-update readouts ``y_t = M_t @ k_t``
        m_final: [d_v, d_k] updated fast-weight matrix ``M_T``
    """
    if keys.ndim != 2 or values.ndim != 2 or keys.shape[0] != values.shape[0]:
        raise ValueError('keys [T, d_k] and values [T, d_v] must be 2D with matching T')
    t_len, d_k = keys.shape
    d_v = values.shape[1]
    dtype = torch.float64  # high precision for exact WY triangular inversion
    device = keys.device

    k = keys.to(dtype=dtype)
    v = values.to(dtype=dtype)
    beta = betas.reshape(t_len).to(dtype=dtype)
    gamma = gammas.reshape(t_len).to(dtype=dtype).clamp(min=1e-6, max=1.0)
    m_init = torch.zeros((d_v, d_k), dtype=dtype, device=device) if m0 is None else m0.to(dtype=dtype)

    if t_len == 0:
        return torch.zeros((0, d_v), dtype=keys.dtype, device=device), m_init.to(dtype=keys.dtype)

    # Log-cumulative decay for stable pairwise transition products
    log_g = torch.log(gamma)
    cum_log_g = torch.cumsum(log_g, dim=0)  # cum_log_g[i] = sum_{s=0}^i log(gamma_s)

    # Pre-read decay from m_init before step i: prod_{s=0}^{i-1} gamma_s
    pre_log_g = torch.cat([torch.zeros(1, dtype=dtype, device=device), cum_log_g[:-1]], dim=0)
    pre_decay = torch.exp(pre_log_g)  # [T]
    # Decay including gamma_i: prod_{s=0}^i gamma_s
    inc_decay = torch.exp(cum_log_g)  # [T]

    # Pairwise decay for i > j: prod_{s=j+1}^i gamma_s = exp(cum_log_g[i] - cum_log_g[j])
    diff_log = cum_log_g[:, None] - cum_log_g[None, :]
    tril_mask = torch.tril(torch.ones((t_len, t_len), dtype=torch.bool, device=device), diagonal=-1)
    pair_decay = torch.where(tril_mask, torch.exp(torch.clamp(diff_log, min=-60.0, max=0.0)), torch.zeros_like(diff_log))

    kk = k @ k.T  # [T, T]
    # Unit lower triangular matrix A = I + L
    l_mat = (beta[:, None] * pair_decay) * kk
    a_mat = torch.eye(t_len, dtype=dtype, device=device) + l_mat

    # Effective corrected values u_i: solve (I + L) u = beta * v - beta * inc_decay * (k @ m_init^T)
    init_proj = k @ m_init.T  # [T, d_v]
    rhs = beta[:, None] * v - (beta * inc_decay)[:, None] * init_proj
    u = torch.linalg.solve_triangular(a_mat, rhs, upper=False, unitriangular=True)  # [T, d_v]

    # Pre-update reads y_i = pre_decay[i] * (m_init @ k_i) + sum_{j < i} (prod_{s=j+1}^{i-1} gamma_s) (k_i^T k_j) u_j
    # Notice for i > j: prod_{s=j+1}^{i-1} gamma_s = exp(pre_log_g[i] - cum_log_g[j])
    read_diff_log = pre_log_g[:, None] - cum_log_g[None, :]
    read_decay = torch.where(tril_mask, torch.exp(torch.clamp(read_diff_log, min=-60.0, max=0.0)), torch.zeros_like(read_diff_log))
    reads = pre_decay[:, None] * init_proj + (read_decay * kk) @ u

    # Final matrix M_T = (prod_{s=0}^{T-1} gamma_s) * m_init + sum_{j=0}^{T-1} (prod_{s=j+1}^{T-1} gamma_s) u_j k_j^T
    tail_decay = torch.exp(torch.clamp(cum_log_g[-1] - cum_log_g, min=-60.0, max=0.0))  # [T]
    total_decay = float(inc_decay[-1].item())
    m_final = total_decay * m_init + (u * tail_decay[:, None]).T @ k

    return reads.to(dtype=keys.dtype), m_final.to(dtype=keys.dtype)


def sequential_gated_delta_reference(
    keys: torch.Tensor,
    values: torch.Tensor,
    betas: torch.Tensor,
    gammas: torch.Tensor,
    m0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential reference for ``chunk_wy_gated_delta``."""
    t_len, d_k = keys.shape
    d_v = values.shape[1]
    m = torch.zeros((d_v, d_k), dtype=keys.dtype, device=keys.device) if m0 is None else m0.clone()
    reads = []
    for t in range(t_len):
        k_t = keys[t]
        v_t = values[t]
        b_t = float(betas[t].item())
        g_t = float(gammas[t].item())
        reads.append(m @ k_t)
        m_decayed = g_t * m
        err = m_decayed @ k_t - v_t
        m = m_decayed - b_t * torch.outer(err, k_t)
    out_reads = torch.stack(reads, dim=0) if reads else torch.zeros((0, d_v), dtype=keys.dtype, device=keys.device)
    return out_reads, m


class UniversalFastWeightEngine(nn.Module):
    """Multi-head MIRAS + Gated DeltaNet-2 + Titans-MLP Universal Fast-Weight Memory."""

    def __init__(self, input_dim: int = 32, output_dim: int | None = None, spec: UFWMSpecV1 | None = None):
        super().__init__()
        if type(input_dim) is not int or not 1 <= input_dim <= 100_000:
            raise ValueError('input_dim must be an integer in [1, 100000]')
        self.spec = spec or UFWMSpecV1(enabled=True)
        self.input_dim = int(input_dim)
        self.output_dim = int(input_dim if output_dim is None else output_dim)
        if self.output_dim < 1 or self.output_dim > 100_000:
            raise ValueError('output_dim must be in [1, 100000]')

        self.pool_dim = min(64, self.input_dim)
        h = self.spec.num_heads
        dk = self.spec.key_dim
        dv = self.spec.value_dim
        dh = self.spec.mlp_hidden_dim
        c_dim = max(1, self.spec.context_dim)

        gen = torch.Generator(device='cpu').manual_seed(self.spec.seed + _UFWM_SEED_OFFSET)

        def _lin(in_f: int, out_f: int, *, bias: bool = True, scale: float = 0.08, zero: bool = False) -> nn.Linear:
            layer = nn.Linear(in_f, out_f, bias=bias)
            with torch.no_grad():
                if zero:
                    layer.weight.zero_()
                else:
                    layer.weight.copy_(torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * scale)
                if bias and layer.bias is not None:
                    layer.bias.zero_()
            return layer

        # Slow meta-learned / fixed projections (produce keys, values, decoupled erase & write gates)
        self.key_proj = _lin(self.pool_dim, h * dk, bias=False, scale=1.0 / math.sqrt(self.pool_dim))
        self.val_proj = _lin(self.pool_dim, h * dv, bias=False, scale=1.0 / math.sqrt(self.pool_dim))
        self.query_proj = _lin(self.pool_dim, h * dk, bias=False, scale=1.0 / math.sqrt(self.pool_dim))

        # Gated DeltaNet-2 decoupled channel-wise erase (key-side) & write (value-side) gates
        self.erase_gate = _lin(self.pool_dim + c_dim, h * dk, bias=True, scale=0.05)
        self.write_gate = _lin(self.pool_dim + c_dim, h * dv, bias=True, scale=0.05)
        with torch.no_grad():
            self.erase_gate.bias.fill_(-2.0)  # conservative default erasure
            self.write_gate.bias.fill_(0.0)   # balanced write commitment

        # Soft router blending multi-head linear associative memory vs deep TTT-MLP memory
        self.hybrid_router = _lin(self.pool_dim + c_dim, 2, bias=True, scale=0.05)
        self.mlp_key_proj = _lin(self.pool_dim, dk, bias=False, scale=1.0 / math.sqrt(self.pool_dim))
        self.mlp_val_proj = _lin(self.pool_dim, dv, bias=False, scale=1.0 / math.sqrt(self.pool_dim))

        # Output projection back to pooled/host space (scaled by alpha ramp for zero-step neutrality)
        self.head_merge = _lin(h * dv, dv, bias=False, scale=1.0 / math.sqrt(h * dv))
        self.out_proj = _lin(dv, min(64, self.output_dim), bias=False, scale=0.06)

        # Scrambled-key permutation buffer for negative control mode
        perm = torch.randperm(dk, generator=gen)
        self.register_buffer('_scramble_perm', perm)

        # Fast-weight buffers (adapted online at test time, never requiring autograd)
        self.register_buffer('fast_M', torch.zeros((h, dv, dk), dtype=torch.float32))
        self.register_buffer('fast_S', torch.zeros((h, dv, dk), dtype=torch.float32))

        # Initial templates for nonlinear TTT-MLP fast weights (small orthogonal-like init so gradients flow)
        w1_init = torch.randn((dh, dk), generator=gen, dtype=torch.float32) * (0.25 / math.sqrt(dk))
        w2_init = torch.zeros((dv, dh), dtype=torch.float32)
        self.register_buffer('_mlp_w1_init', w1_init)
        self.register_buffer('_mlp_w2_init', w2_init)
        self.register_buffer('mlp_w1', w1_init.clone())
        self.register_buffer('mlp_b1', torch.zeros(dh, dtype=torch.float32))
        self.register_buffer('mlp_w2', w2_init.clone())
        self.register_buffer('mlp_s_w1', torch.zeros_like(w1_init))
        self.register_buffer('mlp_s_b1', torch.zeros(dh, dtype=torch.float32))
        self.register_buffer('mlp_s_w2', torch.zeros_like(w2_init))

        self.step_count = 0
        self.inner_updates = 0
        self.ramp_progress = 0
        self.last_surprise = 0.0
        self.last_inner_loss = 0.0
        self.last_erase_mean = 0.0
        self.last_write_mean = 0.0
        self.last_router_mlp_weight = 0.5
        self.last_reward_signal = 0.0

    @property
    def alpha(self) -> float:
        if not self.spec.enabled or self.spec.observe_only or self.spec.gain == 0.0:
            return 0.0
        if self.spec.ramp_steps <= 0:
            return self.spec.gain if self.ramp_progress > 0 else 0.0
        return self.spec.gain * min(1.0, self.ramp_progress / float(self.spec.ramp_steps))

    def reset_fast_weights(self) -> None:
        self.fast_M.zero_()
        self.fast_S.zero_()
        self.mlp_w1.copy_(self._mlp_w1_init)
        self.mlp_b1.zero_()
        self.mlp_w2.copy_(self._mlp_w2_init)
        self.mlp_s_w1.zero_()
        self.mlp_s_b1.zero_()
        self.mlp_s_w2.zero_()
        self.step_count = 0
        self.inner_updates = 0
        self.ramp_progress = 0
        self.last_surprise = 0.0
        self.last_inner_loss = 0.0
        self.last_erase_mean = 0.0
        self.last_write_mean = 0.0
        self.last_router_mlp_weight = 0.5
        self.last_reward_signal = 0.0

    def _pool_input(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.detach().reshape(-1).to(dtype=torch.float32)
        if flat.numel() == self.pool_dim:
            return flat
        if flat.numel() < self.pool_dim:
            return F.pad(flat, (0, self.pool_dim - flat.numel()))
        return F.adaptive_avg_pool1d(flat.reshape(1, 1, -1), self.pool_dim).reshape(self.pool_dim)

    def _align_context(self, context: torch.Tensor | None) -> torch.Tensor:
        c_dim = max(1, self.spec.context_dim)
        if context is None or self.spec.context_dim == 0:
            return torch.zeros(c_dim, dtype=torch.float32)
        c = context.detach().reshape(-1).to(dtype=torch.float32)
        if c.numel() < c_dim:
            return F.pad(c, (0, c_dim - c.numel()))
        return c[:c_dim]

    @staticmethod
    def _silu_and_grad(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sig = torch.sigmoid(z)
        act = z * sig
        grad = sig * (1.0 + z * (1.0 - sig))
        return act, grad

    @torch.no_grad()
    def step(
        self,
        x: torch.Tensor,
        *,
        target_signal: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        surprisal: float = 0.0,
        dopamine: float = 0.5,
        acetylcholine: float = 0.5,
        astrocyte_ca: float = 0.1,
        advance: bool = True,
        adapt: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Query Universal Fast-Weight Memory and optionally execute test-time adaptation."""
        if not self.spec.enabled:
            return torch.zeros(self.output_dim, dtype=torch.float32, device=x.device), {'enabled': False}

        p = self._pool_input(x)
        ctx = self._align_context(context)
        joint = torch.cat([p, ctx], dim=0)
        h, dk, dv = self.spec.num_heads, self.spec.key_dim, self.spec.value_dim
        mode = self.spec.mode

        # 1. Project queries, keys, values
        q_heads = F.normalize(self.query_proj(p).reshape(h, dk), p=2, dim=-1)
        k_heads = F.normalize(self.key_proj(p).reshape(h, dk), p=2, dim=-1)
        if mode == 'scrambled_control':
            shift = int((self.step_count * 7 + 3) % max(1, dk))
            k_heads = torch.roll(k_heads[:, self._scramble_perm], shifts=shift, dims=-1)

        v_src = p if target_signal is None else self._pool_input(target_signal)
        v_heads = torch.tanh(self.val_proj(v_src)).reshape(h, dv)

        # 2. Multi-head linear associative recall via k_heads/q_heads:
        # Query uses key_proj when self-associative or blended query+key for immediate test-time recall
        q_eff = F.normalize(0.85 * F.normalize(self.key_proj(p).reshape(h, dk), p=2, dim=-1) + 0.15 * q_heads, p=2, dim=-1)
        head_reads = torch.bmm(self.fast_M, q_eff.unsqueeze(-1)).squeeze(-1)
        linear_recall = self.head_merge(head_reads.reshape(h * dv))
        v_merged_target = self.head_merge(v_heads.reshape(h * dv))

        # 3. Nonlinear Residual Titans-MLP recall: learns nonlinear residual (v_target - linear_recall)
        q_mlp = F.normalize(self.mlp_key_proj(p), p=2, dim=-1)
        if mode == 'scrambled_control':
            k_mlp = torch.roll(q_mlp[self._scramble_perm], shifts=int((self.step_count * 5 + 1) % max(1, dk)), dims=-1)
        else:
            k_mlp = q_mlp
        v_mlp_full = v_merged_target
        z1_q = self.mlp_w1 @ q_mlp + self.mlp_b1
        h1_q, _ = self._silu_and_grad(z1_q)
        mlp_recall = self.mlp_w2 @ h1_q

        # 4. Mode-specific readout blending (Residual-TTT composition for hybrid_universal)
        router_probs = F.softmax(self.hybrid_router(joint), dim=-1)
        w_mlp = float(router_probs[1].item())
        if mode == 'titans_mlp':
            combined_v = mlp_recall
            w_mlp = 1.0
        elif mode in ('miras_gdn2', 'coupled_delta', 'linear_hebbian', 'scrambled_control'):
            combined_v = linear_recall
            w_mlp = 0.0
        else:
            # Residual-TTT: linear associative base + gated nonlinear MLP residual
            combined_v = linear_recall + w_mlp * mlp_recall

        # Project to output_dim with smooth ramp alpha (exact zero on step 0 before ramp advances)
        alpha_now = self.alpha
        short_curr = torch.tanh(self.out_proj(combined_v))
        if short_curr.numel() == self.output_dim:
            full_curr = short_curr * alpha_now
        else:
            repeats = (self.output_dim + short_curr.numel() - 1) // short_curr.numel()
            full_curr = (short_curr.repeat(repeats)[: self.output_dim]) * alpha_now

        # 5. Compute self-supervised test-time prediction error & normalized surprise
        pred_err_vec = combined_v - v_merged_target
        err_sq = float((pred_err_vec ** 2).mean().item())
        val_sq = float((v_merged_target ** 2).mean().item())
        norm_surprise = err_sq / (err_sq + val_sq + 1e-6)
        total_surprise = float(np.clip(0.5 * norm_surprise + 0.5 * min(1.0, max(0.0, float(surprisal))), 0.0, 1.0))

        # 6. Online Test-Time Fast-Weight Update (strictly gated by adapt=True)
        erase_mean = 0.0
        write_mean = 0.0
        if adapt:
            if self.spec.neuromod_coupled:
                da_mod = float(np.clip(0.6 + 0.8 * float(dopamine) + 0.3 * self.last_reward_signal, 0.2, 2.0))
                ach_mod = float(np.clip(0.6 + 0.9 * float(acetylcholine), 0.3, 2.0))
                ca_mod = float(np.clip(float(astrocyte_ca), 0.0, 1.0))
            else:
                da_mod, ach_mod, ca_mod = 1.0, 1.0, 0.2

            eta_mom = float(np.clip(self.spec.momentum + 0.08 * ca_mod - 0.10 * total_surprise, 0.0, 0.98))
            theta_lr = self.spec.lr * ach_mod * (1.0 + total_surprise)

            if mode == 'linear_hebbian':
                # Classical outer-product Hebbian with uniform scalar decay (baseline control)
                m_next = (1.0 - self.spec.erase_scale) * self.fast_M + (0.5 * theta_lr) * torch.bmm(
                    v_heads.unsqueeze(-1), k_heads.unsqueeze(1)
                )
                erase_mean = self.spec.erase_scale
                write_mean = 1.0
            elif mode == 'coupled_delta':
                # Single coupled scalar gate for both decay and delta write (original Gated DeltaNet control)
                g_coupled = torch.sigmoid(self.write_gate(joint)).reshape(h, dv).mean(dim=-1, keepdim=True).unsqueeze(-1)
                m_erased = self.fast_M * (1.0 - self.spec.erase_scale * g_coupled)
                err_post_erase = torch.bmm(m_erased, k_heads.unsqueeze(-1)).squeeze(-1) - v_heads
                grad_m = torch.bmm(err_post_erase.unsqueeze(-1), k_heads.unsqueeze(1))
                m_next = m_erased - theta_lr * g_coupled * grad_m
                erase_mean = float((self.spec.erase_scale * g_coupled).mean().item())
                write_mean = float(g_coupled.mean().item())
            else:
                # Full MIRAS + Gated DeltaNet-2: decoupled channel-wise key-erase & value-write + surprise momentum
                e_gate = torch.sigmoid(self.erase_gate(joint)).reshape(h, dk)                  # [H, dk]
                b_gate = torch.sigmoid(self.write_gate(joint)).reshape(h, dv) * (
                    self.spec.write_scale * da_mod
                )                                                                              # [H, dv]
                decay_k = (1.0 - self.spec.erase_scale * e_gate).clamp(0.0, 1.0)               # [H, dk]
                m_erased = self.fast_M * decay_k.unsqueeze(1)                                  # [H, dv, dk]
                err_post = torch.bmm(m_erased, k_heads.unsqueeze(-1)).squeeze(-1) - v_heads    # [H, dv]
                weighted_err = b_gate * err_post                                               # [H, dv]
                grad_m = torch.bmm(weighted_err.unsqueeze(-1), k_heads.unsqueeze(1))           # [H, dv, dk]
                self.fast_S.mul_(eta_mom).add_(grad_m, alpha=-theta_lr)
                self.fast_S.clamp_(-self.spec.weight_bound, self.spec.weight_bound)
                m_next = m_erased + self.fast_S
                erase_mean = float((self.spec.erase_scale * e_gate).mean().item())
                write_mean = float(b_gate.mean().item())

            self.fast_M.copy_(m_next.clamp(-self.spec.weight_bound, self.spec.weight_bound))

            # Update nonlinear Titans-MLP fast weights via exact closed-form analytical gradients
            if mode in ('hybrid_universal', 'titans_mlp'):
                if mode == 'hybrid_universal':
                    post_lin_heads = torch.bmm(self.fast_M, q_eff.unsqueeze(-1)).squeeze(-1)
                    post_lin = self.head_merge(post_lin_heads.reshape(h * dv))
                    v_mlp_target = v_mlp_full - post_lin
                else:
                    v_mlp_target = v_mlp_full
                z1 = self.mlp_w1 @ k_mlp + self.mlp_b1
                h1, silu_prime = self._silu_and_grad(z1)
                pred_mlp = self.mlp_w2 @ h1
                err_mlp = pred_mlp - v_mlp_target  # [dv]

                grad_w2 = torch.outer(err_mlp, h1)                        # [dv, dh]
                delta_h1 = (self.mlp_w2.T @ err_mlp) * silu_prime         # [dh]
                grad_w1 = torch.outer(delta_h1, k_mlp)                    # [dh, dk]
                grad_b1 = delta_h1

                mlp_theta = self.spec.mlp_lr * ach_mod * da_mod * (1.0 + total_surprise)
                mlp_decay = 1.0 - 0.25 * self.spec.erase_scale
                self.mlp_s_w2.mul_(eta_mom).add_(grad_w2, alpha=-mlp_theta).clamp_(-self.spec.weight_bound, self.spec.weight_bound)
                self.mlp_s_w1.mul_(eta_mom).add_(grad_w1, alpha=-mlp_theta).clamp_(-self.spec.weight_bound, self.spec.weight_bound)
                self.mlp_s_b1.mul_(eta_mom).add_(grad_b1, alpha=-mlp_theta).clamp_(-self.spec.weight_bound, self.spec.weight_bound)

                self.mlp_w2.mul_(mlp_decay).add_(self.mlp_s_w2).clamp_(-self.spec.weight_bound, self.spec.weight_bound)
                self.mlp_w1.mul_(mlp_decay).add_(self.mlp_s_w1).clamp_(-self.spec.weight_bound, self.spec.weight_bound)
                self.mlp_b1.mul_(mlp_decay).add_(self.mlp_s_b1).clamp_(-self.spec.weight_bound, self.spec.weight_bound)

            self.inner_updates += 1

        if advance:
            self.step_count += 1
            cap = self.spec.ramp_steps if self.spec.ramp_steps > 0 else 1
            self.ramp_progress = min(cap, self.ramp_progress + 1)
            self.last_surprise = total_surprise
            self.last_inner_loss = err_sq
            self.last_erase_mean = erase_mean
            self.last_write_mean = write_mean
            self.last_router_mlp_weight = w_mlp

        return full_curr.to(device=x.device, dtype=x.dtype), self.summary()

    def observe_outcome(self, reward: float) -> None:
        self.last_reward_signal = float(np.clip(reward, -2.0, 2.0))

    def summary(self) -> dict[str, Any]:
        return {
            'schema': UFWM_STATE_SCHEMA,
            'enabled': bool(self.spec.enabled),
            'mode': self.spec.mode,
            'num_heads': int(self.spec.num_heads),
            'key_dim': int(self.spec.key_dim),
            'value_dim': int(self.spec.value_dim),
            'step_count': int(self.step_count),
            'inner_updates': int(self.inner_updates),
            'alpha': round(float(self.alpha), 6),
            'last_surprise': round(float(self.last_surprise), 5),
            'last_inner_loss': round(float(self.last_inner_loss), 6),
            'last_erase_mean': round(float(self.last_erase_mean), 5),
            'last_write_mean': round(float(self.last_write_mean), 5),
            'router_mlp_weight': round(float(self.last_router_mlp_weight), 4),
            'linear_memory_norm': round(float(self.fast_M.norm().item()), 5),
            'momentum_norm': round(float(self.fast_S.norm().item()), 5),
            'mlp_memory_norm': round(float((self.mlp_w1.norm() + self.mlp_w2.norm()).item()), 5),
            'fast_parameter_count': int(
                self.fast_M.numel() + self.mlp_w1.numel() + self.mlp_b1.numel() + self.mlp_w2.numel()
            ),
        }

    def export_state(self) -> dict[str, Any]:
        return {
            'schema': UFWM_STATE_SCHEMA,
            'schema_version': 2,
            'spec': self.spec.to_dict(),
            'spec_digest': self.spec.spec_digest,
            'step_count': int(self.step_count),
            'inner_updates': int(self.inner_updates),
            'ramp_progress': int(self.ramp_progress),
            'last_surprise': float(self.last_surprise),
            'last_inner_loss': float(self.last_inner_loss),
            'last_erase_mean': float(self.last_erase_mean),
            'last_write_mean': float(self.last_write_mean),
            'last_router_mlp_weight': float(self.last_router_mlp_weight),
            'last_reward_signal': float(self.last_reward_signal),
            'state_dict': {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }

    def import_state(self, state: Mapping[str, Any]) -> None:
        """Validate full UFWM checkpoint before mutating live tensors."""
        if not isinstance(state, Mapping):
            raise ValueError('UFWM state must be a mapping')
        if state.get('schema') != UFWM_STATE_SCHEMA or state.get('schema_version') != 2:
            raise ValueError('unsupported UFWM state schema')
        saved_spec_dict = state.get('spec')
        if not isinstance(saved_spec_dict, Mapping):
            raise ValueError('UFWM state missing spec')
        saved_spec = UFWMSpecV1.from_dict(saved_spec_dict)
        if saved_spec.spec_digest != self.spec.spec_digest:
            raise ValueError('UFWM spec digest mismatch on import_state')

        sd = state.get('state_dict')
        if not isinstance(sd, Mapping):
            raise ValueError('UFWM state_dict must be a mapping')
        expected = self.state_dict()
        if set(sd.keys()) != set(expected.keys()):
            raise ValueError('UFWM state_dict keys mismatch')
        validated_sd: dict[str, torch.Tensor] = {}
        for k, target in expected.items():
            t = torch.as_tensor(sd[k], dtype=target.dtype)
            if t.shape != target.shape or not torch.isfinite(t).all():
                raise ValueError(f'UFWM tensor {k} has invalid shape or non-finite values')
            validated_sd[k] = t.clone()

        ints = {}
        for iname in ('step_count', 'inner_updates', 'ramp_progress'):
            val = state.get(iname)
            if type(val) is not int or val < 0:
                raise ValueError(f'UFWM {iname} must be a non-negative int')
            ints[iname] = val

        floats = {}
        for fname in (
            'last_surprise', 'last_inner_loss', 'last_erase_mean',
            'last_write_mean', 'last_router_mlp_weight', 'last_reward_signal',
        ):
            val = float(state.get(fname, 0.0))
            if not math.isfinite(val):
                raise ValueError(f'UFWM {fname} must be finite')
            floats[fname] = val

        # Commit atomically after validation succeeds
        self.load_state_dict(validated_sd)
        for k, v in ints.items():
            setattr(self, k, v)
        for k, v in floats.items():
            setattr(self, k, v)
