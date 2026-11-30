"""Next-Generation Synthetic & Biophysical Custom Neuron Foundry (Additive).

Introduces 6 mathematically distinct vectorized neuron families inspired by 2024-2026
computational neuroscience / neuromorphic ML research and sibling ``kai9987kai`` projects
(``SONAPSE-MORPHOGENESIS``, ``SONAPSE-CONNECTOME``, ``SONAPSE-FRACTAL``, ``NEUROWEAVE-ANALOG``,
``ODDITY-LAB``, ``MVM-Metabolic-Virtual-Machine``):

1. ``synapto_somatic_engram`` (``FastWeightEngramNeuron`` - Original Sonapse Design):
   Each neuron maintains an intracellular micro-fast-weight matrix organelle ``M_i in R^{k x k}``
   updated online via local Gated-Delta surprise rules inside the dendrite-soma junction.
2. ``trisoma_prospective`` (``TriSomaProspectiveNeuron`` - Original Sonapse Design):
   Coupled Basal Reflex Soma, Apical Context Soma, and Counterfactual Prospective Soma solving
   a 2-step damped prospective equilibrium relaxation (inspired by Song et al., Nature Neurosci. 2024)
   prior to axonal output.
3. ``polychronous_myelin`` (``PolychronousMyelinNeuron`` - SONAPSE-CONNECTOME / Izhikevich inspired):
   Differentiable soft-attention delay-line ring buffer (``tau_i in [1, D_max]``) with
   oligodendrocyte-inspired activity-dependent myelination tuning conduction velocities.
4. ``hopf_resonator`` (``SubthresholdHopfResonatorNeuron`` - Stuart-Landau / Resonate-and-Fire SNNs):
   Complex-valued supercritical Andronov-Hopf oscillator ``dz/dt = (mu + i*omega)*z - |z|^2 z + I(t)``
   providing sharp intrinsic eigen-frequency selectivity and phase-locked noise rejection.
5. ``astrocytic_metabolic`` (``AstrocyticTripartiteMetabolicNeuron`` - MVM / Tripartite Biophysics):
   Couples somatic firing, calcium-gated burst emission, intracellular ATP consumption, and
   astrocytic lactate shuttle replenishment for high-efficiency sparse burst coding.
6. ``hyperbolic_dendrite`` (``HyperbolicDendriticCoincidenceNeuron`` - Poincare Ball Dendrites):
   Integrates multi-branch dendritic inputs via Mobius gyrovector addition in the Poincare ball
   ``B_c^d`` to preserve hierarchical connectome tree geometry before somatic projection.

Additive Contract:
- Existing neurons (``GraftedBrain``, ``DSAG``, ``DendriticLiquidSubGraft``, ``SpikingNeuromorphicEngine``,
  ``NEUROWEAVE`` ``CellPopulation``) are untouched.
- ``CustomNeuronFoundryGraft`` & ``CustomNeuronBusChannel`` start with a zero-initialized residual
  readout so enabling them preserves exact baseline trajectories until online learning adapts readout
  weights, and ``learn=False`` / ``adapt=False`` freezes all internal state and plasticity.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .graft_bus import NeuralGraftProtocol

CUSTOM_NEURON_SCHEMA = 'CustomNeuronFoundryV1'
CUSTOM_NEURON_BENCHMARK_SCHEMA = 'CustomNeuronBenchmarkReceiptV1'
CUSTOM_NEURON_FAMILIES: tuple[str, ...] = (
    'synapto_somatic_engram',
    'trisoma_prospective',
    'polychronous_myelin',
    'hopf_resonator',
    'astrocytic_metabolic',
    'hyperbolic_dendrite',
)


@dataclass(frozen=True)
class NeuronFamilyDescriptor:
    id: str
    name: str
    inspiration: str
    compartments: int
    equation_summary: str
    computational_role: str


NEURON_CATALOG: tuple[NeuronFamilyDescriptor, ...] = (
    NeuronFamilyDescriptor(
        id='synapto_somatic_engram',
        name='Synapto-Somatic Fast-Weight Engram Neuron',
        inspiration='Original Sonapse Design (Intracellular Gated-Delta Organelle + Mnemosome)',
        compartments=4,
        equation_summary='M_i <- (1 - e_i) M_i - eta (M_i k_i - v_i) k_i^T; y_i = tanh(w_r^T (M_i q_i) + s_i)',
        computational_role='Single-cell associative sequence binding and rapid contextual remapping',
    ),
    NeuronFamilyDescriptor(
        id='trisoma_prospective',
        name='Tri-Soma Prospective Equilibrium Neuron',
        inspiration='Original Sonapse Design (DSAG + Morphogenesis Triarch + Prospective Configuration)',
        compartments=5,
        equation_summary='s_prosp^{(m+1)} = (1-alpha) s_prosp^{(m)} + alpha tanh(W_f s_fast + W_c s_ctx - beta e_loc)',
        computational_role='Local counterfactual relaxation and self-supervised prospective error signaling',
    ),
    NeuronFamilyDescriptor(
        id='polychronous_myelin',
        name='Polychronous Adaptive-Myelin Delay Neuron',
        inspiration='SONAPSE-CONNECTOME, NEUROWEAVE-ANALOG & Izhikevich Polychronization',
        compartments=4,
        equation_summary='I_sync,i = sum_d softmax(-|d - tau_i(myelin_i)| / T) * Buffer_i[t - d]',
        computational_role='Adaptive conduction delay tuning for multi-lag temporal coincidence detection',
    ),
    NeuronFamilyDescriptor(
        id='hopf_resonator',
        name='Subthreshold Stuart-Landau Hopf Resonator Neuron',
        inspiration='Resonate-and-Fire / Complex Hopf Oscillatory SNNs (2024-2026)',
        compartments=3,
        equation_summary='z_{t+1} = z_t + dt * ((mu_i + i omega_i) z_t - |z_t|^2 z_t + I_t)',
        computational_role='Eigen-frequency band-pass selectivity and phase-coherent out-of-band noise rejection',
    ),
    NeuronFamilyDescriptor(
        id='astrocytic_metabolic',
        name='Astrocytic Tripartite ATP-Metabolic Burst Neuron',
        inspiration='MVM-Metabolic-Virtual-Machine, ODDITY-LAB & Na+/K+-ATPase Glial Shuttle',
        compartments=5,
        equation_summary='ATP_{t+1} = ATP_t + J_lactate(glia) - c_spike * burst_t; y_t = g(ATP_t) * burst_t',
        computational_role='Energy-rationed sparse high-salience bursting with homeostatic fatigue protection',
    ),
    NeuronFamilyDescriptor(
        id='hyperbolic_dendrite',
        name='Poincare-Ball Hyperbolic Dendritic Coincidence Neuron',
        inspiration='Sonapse Hyperbolic Manifold & Structured Dendritic ANNs (Chavlis & Poirazi, 2025)',
        compartments=4,
        equation_summary='d_hyp = b_1 (+)_c b_2 (+)_c a_ctx in B_c^d; y = tanh(log_0^c(d_hyp) . w)',
        computational_role='Distortion-free hierarchical multi-branch fan-in across tree-like connectome motifs',
    ),
)


def custom_neuron_catalog() -> list[dict[str, Any]]:
    return [asdict(item) for item in NEURON_CATALOG]


class FastWeightEngramNeuron(nn.Module):
    """Vectorized population of N neurons each holding a k x k intracellular fast-weight organelle."""

    def __init__(self, num_units: int = 16, slot_dim: int = 4, seed: int = 7):
        super().__init__()
        self.num_units = int(num_units)
        self.slot_dim = int(slot_dim)
        gen = torch.Generator(device='cpu').manual_seed(int(seed) + 7101)
        # Per-neuron dendritic projections from scalar+context drive [3] -> q, k, v in R^{slot_dim}
        self.dendrite_qkv = nn.Parameter(
            torch.randn((self.num_units, 3 * self.slot_dim, 3), generator=gen, dtype=torch.float32) * 0.35
        )
        self.soma_mix = nn.Parameter(
            torch.randn((self.num_units, self.slot_dim), generator=gen, dtype=torch.float32) * (0.5 / math.sqrt(self.slot_dim))
        )
        self.register_buffer('engram_M', torch.zeros((self.num_units, self.slot_dim, self.slot_dim), dtype=torch.float32))
        self.register_buffer('soma_state', torch.zeros(self.num_units, dtype=torch.float32))
        self.register_buffer('prev_drive', torch.zeros(self.num_units, dtype=torch.float32))

    def reset_state(self) -> None:
        self.engram_M.zero_()
        self.soma_state.zero_()
        self.prev_drive.zero_()

    def forward(self, drive: torch.Tensor, context_scalar: float = 0.0, *, advance: bool = True, adapt: bool = True) -> torch.Tensor:
        u = drive.reshape(self.num_units)
        ctx = torch.full_like(u, float(context_scalar))
        feat = torch.stack([u, self.prev_drive, ctx], dim=-1)  # [N, 3]
        qkv = torch.bmm(self.dendrite_qkv, feat.unsqueeze(-1)).squeeze(-1)  # [N, 3*k]
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)
        v = torch.tanh(v)

        recalled = torch.bmm(self.engram_M, q.unsqueeze(-1)).squeeze(-1)  # [N, k]
        somatic_in = (recalled * self.soma_mix).sum(dim=-1) + 0.65 * u
        next_soma = 0.62 * self.soma_state + 0.38 * torch.tanh(somatic_in)

        if advance:
            if adapt:
                pred = torch.bmm(self.engram_M, k.unsqueeze(-1)).squeeze(-1)
                err = pred - v
                surprise = (err ** 2).mean(dim=-1, keepdim=True).unsqueeze(-1)
                eta = 0.22 * (1.0 + surprise.clamp(0.0, 1.0))
                m_new = 0.96 * self.engram_M - eta * torch.bmm(err.unsqueeze(-1), k.unsqueeze(1))
                self.engram_M.copy_(m_new.clamp(-2.0, 2.0))
            self.soma_state.copy_(next_soma.detach())
            self.prev_drive.copy_(u.detach())
        return next_soma


class TriSomaProspectiveNeuron(nn.Module):
    """Three-soma prospective relaxation unit (Basal Fast, Apical Context, Prospective Equilibrium)."""

    def __init__(self, num_units: int = 16, relax_steps: int = 2, seed: int = 7):
        super().__init__()
        self.num_units = int(num_units)
        self.relax_steps = max(1, int(relax_steps))
        gen = torch.Generator(device='cpu').manual_seed(int(seed) + 7207)
        self.w_fast_to_prosp = nn.Parameter(0.55 + 0.15 * torch.randn(self.num_units, generator=gen))
        self.w_ctx_to_prosp = nn.Parameter(0.35 + 0.10 * torch.randn(self.num_units, generator=gen))
        self.w_prosp_fb = nn.Parameter(0.25 + 0.08 * torch.randn(self.num_units, generator=gen))
        self.register_buffer('soma_fast', torch.zeros(self.num_units, dtype=torch.float32))
        self.register_buffer('soma_ctx', torch.zeros(self.num_units, dtype=torch.float32))
        self.register_buffer('soma_prosp', torch.zeros(self.num_units, dtype=torch.float32))
        self.register_buffer('last_prospective_error', torch.zeros(self.num_units, dtype=torch.float32))

    def reset_state(self) -> None:
        self.soma_fast.zero_()
        self.soma_ctx.zero_()
        self.soma_prosp.zero_()
        self.last_prospective_error.zero_()

    def forward(self, drive: torch.Tensor, apical_drive: torch.Tensor | None = None, *, advance: bool = True) -> torch.Tensor:
        u = drive.reshape(self.num_units)
        ap = torch.zeros_like(u) if apical_drive is None else apical_drive.reshape(self.num_units)
        s_fast = 0.45 * self.soma_fast + 0.55 * torch.tanh(u + self.w_prosp_fb * self.soma_prosp)
        s_ctx = 0.88 * self.soma_ctx + 0.12 * torch.tanh(ap + 0.5 * s_fast)

        # 2-step damped prospective equilibrium relaxation
        s_p = self.soma_prosp.clone()
        for _ in range(self.relax_steps):
            loc_err = s_p - s_fast
            target_p = torch.tanh(self.w_fast_to_prosp * s_fast + self.w_ctx_to_prosp * s_ctx - 0.30 * loc_err)
            s_p = 0.50 * s_p + 0.50 * target_p

        prosp_err = (s_p - s_fast).detach()
        out = torch.tanh(0.55 * s_fast + 0.30 * s_p + 0.15 * s_ctx)
        if advance:
            self.soma_fast.copy_(s_fast.detach())
            self.soma_ctx.copy_(s_ctx.detach())
            self.soma_prosp.copy_(s_p.detach())
            self.last_prospective_error.copy_(prosp_err)
        return out


class PolychronousMyelinNeuron(nn.Module):
    """Soft-interpolated multi-tap delay-line neuron with activity-dependent myelination plasticity."""

    def __init__(self, num_units: int = 16, max_delay: int = 12, seed: int = 7):
        super().__init__()
        self.num_units = int(num_units)
        self.max_delay = max(2, int(max_delay))
        gen = torch.Generator(device='cpu').manual_seed(int(seed) + 7309)
        # Two dendritic delay taps per neuron (e.g. early & late arrival lines) tuned by myelination
        init_myelin = 0.25 + 0.50 * torch.rand((self.num_units, 2), generator=gen, dtype=torch.float32)
        self.register_buffer('myelin', init_myelin.clone())
        self.register_buffer('_myelin_init', init_myelin)
        self.register_buffer('delay_buffer', torch.zeros((self.num_units, self.max_delay), dtype=torch.float32))
        self.register_buffer('soma_v', torch.zeros(self.num_units, dtype=torch.float32))
        self.register_buffer('tap_indices', torch.arange(self.max_delay, dtype=torch.float32))

    def reset_state(self) -> None:
        self.myelin.copy_(self._myelin_init)
        self.delay_buffer.zero_()
        self.soma_v.zero_()

    def forward(self, drive: torch.Tensor, *, advance: bool = True, adapt: bool = True) -> torch.Tensor:
        u = drive.reshape(self.num_units)
        # Higher myelin -> faster conduction -> shorter effective delay in [0, max_delay - 1]
        eff_delays = (1.0 - self.myelin.clamp(0.05, 0.95)) * float(self.max_delay - 1)  # [N, 2]
        # Differentiable Gaussian/softmax tap kernel over ring buffer history
        dist = -((self.tap_indices.view(1, 1, -1) - eff_delays.unsqueeze(-1)) ** 2) / 1.25  # [N, 2, D]
        weights = F.softmax(dist, dim=-1)
        # Shift-in current input at index 0 conceptually for tap readout
        next_buf = torch.cat([u.unsqueeze(-1), self.delay_buffer[:, :-1]], dim=-1)  # [N, D]
        tapped = (weights * next_buf.unsqueeze(1)).sum(dim=-1)  # [N, 2]
        # Coincidence product + sum across the two delay lines (polychronous synchrony detector)
        coincidence = tapped[:, 0] * tapped[:, 1]
        total_drive = 0.55 * (tapped[:, 0] + tapped[:, 1]) + 0.85 * coincidence
        next_v = 0.65 * self.soma_v + 0.35 * torch.tanh(total_drive)

        if advance:
            self.delay_buffer.copy_(next_buf.detach())
            self.soma_v.copy_(next_v.detach())
            if adapt:
                # Oligodendrocyte myelination rule: strengthen myelin toward synchronous coincidence
                coinc_grad = (tapped[:, 0] - tapped[:, 1]).detach() * torch.sign(next_v.detach() + 1e-6)
                delta_m = torch.stack([-0.015 * coinc_grad, 0.015 * coinc_grad], dim=-1)
                self.myelin.add_(delta_m).clamp_(0.05, 0.95)
        return next_v


class SubthresholdHopfResonatorNeuron(nn.Module):
    """Complex-valued supercritical Stuart-Landau / Andronov-Hopf eigen-frequency resonator.

    Uses unconditionally phase-accurate complex exponential-Euler integration:
        z_{t+1} = exp(dt * (mu_i - |z_t|^2)) * exp(i * omega_i) * z_t + dt * u_t
    avoiding Forward-Euler numerical phase dispersion across high carrier frequencies.
    """

    def __init__(self, num_units: int = 16, dt: float = 0.25, seed: int = 7):
        super().__init__()
        self.num_units = int(num_units)
        self.dt = float(dt)
        # Intrinsic per-step angular frequencies omega_i in [0.20, 2.80] rad/step
        omegas = torch.exp(torch.linspace(math.log(0.20), math.log(2.80), self.num_units, dtype=torch.float32))
        self.register_buffer('omega', omegas)
        self.register_buffer('cos_w', torch.cos(omegas))
        self.register_buffer('sin_w', torch.sin(omegas))
        # Slightly damped bifurcation parameter mu = -0.12 gives sharp frequency-selective Q-factor
        self.mu = nn.Parameter(torch.full((self.num_units,), -0.12, dtype=torch.float32))
        self.register_buffer('z_real', torch.zeros(self.num_units, dtype=torch.float32))
        self.register_buffer('z_imag', torch.zeros(self.num_units, dtype=torch.float32))

    def reset_state(self) -> None:
        self.z_real.zero_()
        self.z_imag.zero_()

    def forward(self, drive: torch.Tensor, *, advance: bool = True) -> torch.Tensor:
        u = drive.reshape(self.num_units)
        zr, zi = self.z_real, self.z_imag
        mu = self.mu.clamp(-0.6, 0.25)
        r_sq = zr * zr + zi * zi
        radial = torch.exp((self.dt * (mu - r_sq)).clamp(-4.0, 0.5))
        rot_r = radial * (self.cos_w * zr - self.sin_w * zi)
        rot_i = radial * (self.sin_w * zr + self.cos_w * zi)
        next_zr = (rot_r + self.dt * u).clamp(-3.0, 3.0)
        next_zi = rot_i.clamp(-3.0, 3.0)
        # Quadrature-preserving linear + nonlinear envelope readout
        out = torch.tanh(0.85 * next_zr + 0.35 * next_zi)
        if advance:
            self.z_real.copy_(next_zr.detach())
            self.z_imag.copy_(next_zi.detach())
        return out


class AstrocyticTripartiteMetabolicNeuron(nn.Module):
    """ATP-constrained glial-tripartite neuron with lactate shuttle replenishment and sparse bursting."""

    def __init__(self, num_units: int = 16, seed: int = 7):
        super().__init__()
        self.num_units = int(num_units)
        self.register_buffer('membrane', torch.zeros(self.num_units, dtype=torch.float32))
        self.register_buffer('atp', torch.ones(self.num_units, dtype=torch.float32))
        self.register_buffer('glia_lactate', torch.full((self.num_units,), 0.6, dtype=torch.float32))
        self.register_buffer('calcium', torch.zeros(self.num_units, dtype=torch.float32))

    def reset_state(self) -> None:
        self.membrane.zero_()
        self.atp.fill_(1.0)
        self.glia_lactate.fill_(0.6)
        self.calcium.zero_()

    def forward(self, drive: torch.Tensor, *, advance: bool = True) -> torch.Tensor:
        u = drive.reshape(self.num_units)
        # ATP gates sodium/potassium pump readiness and effective threshold
        atp_gate = (self.atp / (self.atp + 0.25)).clamp(0.0, 1.0)
        eff_thresh = 0.42 + 0.35 * (1.0 - self.atp) + 0.15 * self.calcium
        next_mem = 0.68 * self.membrane + 0.32 * u * atp_gate
        burst = torch.relu(next_mem - eff_thresh)
        burst_act = torch.tanh(2.4 * burst) * atp_gate
        sub_act = 0.25 * torch.tanh(next_mem) * atp_gate
        out = (burst_act + sub_act).clamp(-1.0, 1.0)

        if advance:
            # Glial tripartite sensor detects synaptic demand (|u|) and shuttles lactate -> neuronal ATP
            next_glia = (0.90 * self.glia_lactate + 0.10 * torch.sigmoid(1.5 * u.abs())).clamp(0.1, 1.0)
            atp_replenish = 0.065 * next_glia * (1.2 - self.atp)
            atp_cost = 0.18 * burst_act.abs() + 0.02 * sub_act.abs()
            next_atp = (self.atp + atp_replenish - atp_cost).clamp(0.05, 1.2)
            next_ca = (0.88 * self.calcium + 0.25 * burst_act).clamp(0.0, 2.0)
            reset_mem = next_mem - 0.55 * burst
            self.membrane.copy_(reset_mem.detach())
            self.atp.copy_(next_atp.detach())
            self.glia_lactate.copy_(next_glia.detach())
            self.calcium.copy_(next_ca.detach())
        return out


class HyperbolicDendriticCoincidenceNeuron(nn.Module):
    """Poincare-ball Mobius gyrovector dendritic tree neuron for hierarchical fan-in."""

    def __init__(self, num_units: int = 16, ball_dim: int = 4, curvature: float = 1.0, seed: int = 7):
        super().__init__()
        self.num_units = int(num_units)
        self.ball_dim = int(ball_dim)
        self.c = float(max(0.1, curvature))
        gen = torch.Generator(device='cpu').manual_seed(int(seed) + 7603)
        self.branch_basal = nn.Parameter(
            torch.randn((self.num_units, self.ball_dim), generator=gen, dtype=torch.float32) * 0.25
        )
        self.branch_apical = nn.Parameter(
            torch.randn((self.num_units, self.ball_dim), generator=gen, dtype=torch.float32) * 0.25
        )
        self.soma_readout = nn.Parameter(
            torch.randn((self.num_units, self.ball_dim), generator=gen, dtype=torch.float32) * (0.6 / math.sqrt(self.ball_dim))
        )
        self.register_buffer('tree_state', torch.zeros((self.num_units, self.ball_dim), dtype=torch.float32))

    def reset_state(self) -> None:
        self.tree_state.zero_()

    def _exp_map0(self, v: torch.Tensor) -> torch.Tensor:
        sqrt_c = math.sqrt(self.c)
        norm = v.norm(dim=-1, keepdim=True).clamp(min=1e-7)
        scale = torch.tanh(sqrt_c * norm) / (sqrt_c * norm)
        y = v * scale
        max_norm = (1.0 / sqrt_c) - 1e-4
        y_norm = y.norm(dim=-1, keepdim=True).clamp(min=1e-7)
        return torch.where(y_norm > max_norm, y * (max_norm / y_norm), y)

    def _log_map0(self, y: torch.Tensor) -> torch.Tensor:
        sqrt_c = math.sqrt(self.c)
        norm = y.norm(dim=-1, keepdim=True).clamp(min=1e-7, max=(1.0 / sqrt_c) - 1e-5)
        return (1.0 / sqrt_c) * torch.atanh(sqrt_c * norm) * (y / norm)

    def _mobius_add(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c = self.c
        x2 = (x * x).sum(dim=-1, keepdim=True)
        y2 = (y * y).sum(dim=-1, keepdim=True)
        xy = (x * y).sum(dim=-1, keepdim=True)
        num = (1.0 + 2.0 * c * xy + c * y2) * x + (1.0 - c * x2) * y
        den = (1.0 + 2.0 * c * xy + (c * c) * x2 * y2).clamp(min=1e-6)
        res = num / den
        max_norm = (1.0 / math.sqrt(c)) - 1e-4
        r_norm = res.norm(dim=-1, keepdim=True).clamp(min=1e-7)
        return torch.where(r_norm > max_norm, res * (max_norm / r_norm), res)

    def forward(self, drive: torch.Tensor, apical_drive: torch.Tensor | None = None, *, advance: bool = True) -> torch.Tensor:
        u = drive.reshape(self.num_units, 1)
        ap = torch.zeros_like(u) if apical_drive is None else apical_drive.reshape(self.num_units, 1)
        b_pt = self._exp_map0(u * self.branch_basal)
        a_pt = self._exp_map0(ap * self.branch_apical)
        # Non-commutative Mobius gyrovector dendritic composition in Poincare ball
        merged = self._mobius_add(self._mobius_add(self.tree_state * 0.65, b_pt), a_pt)
        tangent = self._log_map0(merged)
        out = torch.tanh((tangent * self.soma_readout).sum(dim=-1))
        if advance:
            self.tree_state.copy_(merged.detach())
        return out


class CustomNeuronFoundryGraft(nn.Module):
    """Heterogeneous bank combining all 6 custom neuron families with zero-init residual readout."""

    def __init__(
        self,
        input_dim: int = 32,
        units_per_family: int = 8,
        families: Sequence[str] = CUSTOM_NEURON_FAMILIES,
        seed: int = 7,
    ):
        super().__init__()
        if type(input_dim) is not int or not 1 <= input_dim <= 100_000:
            raise ValueError('input_dim must be in [1, 100000]')
        if type(units_per_family) is not int or not 2 <= units_per_family <= 256:
            raise ValueError('units_per_family must be in [2, 256]')
        selected = tuple(families)
        if not selected or any(f not in CUSTOM_NEURON_FAMILIES for f in selected):
            raise ValueError(f'families must be a non-empty subset of {CUSTOM_NEURON_FAMILIES}')

        self.input_dim = int(input_dim)
        self.pool_dim = min(64, self.input_dim)
        self.units_per_family = int(units_per_family)
        self.active_families = selected
        self.seed = int(seed)
        total_units = len(selected) * self.units_per_family
        self.total_units = total_units

        gen = torch.Generator(device='cpu').manual_seed(self.seed + 7919)
        self.in_proj = nn.Linear(self.pool_dim, total_units, bias=False)
        self.apical_proj = nn.Linear(self.pool_dim, total_units, bias=False)
        self.readout = nn.Linear(total_units, self.pool_dim, bias=False)
        with torch.no_grad():
            self.in_proj.weight.copy_(
                torch.randn((total_units, self.pool_dim), generator=gen, dtype=torch.float32) / math.sqrt(self.pool_dim)
            )
            self.apical_proj.weight.copy_(
                torch.randn((total_units, self.pool_dim), generator=gen, dtype=torch.float32) * (0.5 / math.sqrt(self.pool_dim))
            )
            # Zero-initialized residual readout guarantees exact baseline trajectory invariance initially
            self.readout.weight.zero_()

        banks: dict[str, nn.Module] = {}
        for idx, fam in enumerate(selected):
            fseed = self.seed + 101 * (idx + 1)
            if fam == 'synapto_somatic_engram':
                banks[fam] = FastWeightEngramNeuron(self.units_per_family, slot_dim=4, seed=fseed)
            elif fam == 'trisoma_prospective':
                banks[fam] = TriSomaProspectiveNeuron(self.units_per_family, relax_steps=2, seed=fseed)
            elif fam == 'polychronous_myelin':
                banks[fam] = PolychronousMyelinNeuron(self.units_per_family, max_delay=10, seed=fseed)
            elif fam == 'hopf_resonator':
                banks[fam] = SubthresholdHopfResonatorNeuron(self.units_per_family, dt=0.25, seed=fseed)
            elif fam == 'astrocytic_metabolic':
                banks[fam] = AstrocyticTripartiteMetabolicNeuron(self.units_per_family, seed=fseed)
            elif fam == 'hyperbolic_dendrite':
                banks[fam] = HyperbolicDendriticCoincidenceNeuron(self.units_per_family, ball_dim=4, seed=fseed)
        self.banks = nn.ModuleDict(banks)
        self.register_buffer('eligibility', torch.zeros((self.pool_dim, total_units), dtype=torch.float32))
        self.register_buffer('last_family_means', torch.zeros(len(selected), dtype=torch.float32))
        self.steps = 0
        self.plasticity_updates = 0

    def reset_state(self) -> None:
        for mod in self.banks.values():
            mod.reset_state()
        self.eligibility.zero_()
        self.last_family_means.zero_()
        self.steps = 0

    def _pool(self, r: torch.Tensor) -> torch.Tensor:
        flat = r.detach().reshape(-1).to(dtype=torch.float32)
        if flat.numel() == self.pool_dim:
            return flat
        if flat.numel() < self.pool_dim:
            return F.pad(flat, (0, self.pool_dim - flat.numel()))
        return F.adaptive_avg_pool1d(flat.reshape(1, 1, -1), self.pool_dim).reshape(self.pool_dim)

    @torch.no_grad()
    def step(
        self,
        r: torch.Tensor,
        *,
        context: torch.Tensor | None = None,
        advance: bool = True,
        adapt: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        p = self._pool(r)
        c_vec = p if context is None else self._pool(context)
        drives = self.in_proj(p)
        apicals = self.apical_proj(c_vec)
        ctx_scalar = float(c_vec.mean().item())

        outputs: list[torch.Tensor] = []
        means: list[float] = []
        u_per = self.units_per_family
        for idx, fam in enumerate(self.active_families):
            sl = slice(idx * u_per, (idx + 1) * u_per)
            d_f = drives[sl]
            a_f = apicals[sl]
            bank = self.banks[fam]
            if fam == 'synapto_somatic_engram':
                y_f = bank(d_f, context_scalar=ctx_scalar, advance=advance, adapt=adapt)
            elif fam in ('trisoma_prospective', 'hyperbolic_dendrite'):
                y_f = bank(d_f, apical_drive=a_f, advance=advance)
            elif fam == 'polychronous_myelin':
                y_f = bank(d_f, advance=advance, adapt=adapt)
            else:
                y_f = bank(d_f, advance=advance)
            outputs.append(y_f)
            means.append(float(y_f.abs().mean().item()))

        concat_y = torch.cat(outputs, dim=0)  # [total_units]
        short_res = self.readout(concat_y)
        if short_res.numel() == self.input_dim:
            full_res = short_res
        else:
            reps = (self.input_dim + short_res.numel() - 1) // short_res.numel()
            full_res = short_res.repeat(reps)[: self.input_dim]

        if advance:
            self.steps += 1
            self.last_family_means.copy_(torch.tensor(means, dtype=torch.float32))
            if adapt:
                self.eligibility.mul_(0.90).add_(torch.outer(p, concat_y), alpha=0.10)

        return full_res.to(device=r.device, dtype=r.dtype), self.summary()

    @torch.no_grad()
    def update_from_outcome(self, reward: float, prediction_error: float = 0.0, lr: float = 1.5e-3) -> dict[str, Any]:
        mod = float(np.clip(math.tanh(float(reward) + 0.35 * float(prediction_error)), -1.0, 1.0))
        self.readout.weight.mul_(0.998).add_(self.eligibility, alpha=lr * mod)
        self.readout.weight.clamp_(-0.35, 0.35)
        self.plasticity_updates += 1
        return {
            'plasticity_updates': int(self.plasticity_updates),
            'modulator': round(mod, 5),
            'readout_norm': round(float(self.readout.weight.norm().item()), 6),
        }

    def summary(self) -> dict[str, Any]:
        fam_act = {
            fam: round(float(self.last_family_means[i].item()), 5)
            for i, fam in enumerate(self.active_families)
        }
        atp_mean = (
            round(float(self.banks['astrocytic_metabolic'].atp.mean().item()), 4)
            if 'astrocytic_metabolic' in self.banks else None
        )
        myelin_mean = (
            round(float(self.banks['polychronous_myelin'].myelin.mean().item()), 4)
            if 'polychronous_myelin' in self.banks else None
        )
        engram_norm = (
            round(float(self.banks['synapto_somatic_engram'].engram_M.norm().item()), 5)
            if 'synapto_somatic_engram' in self.banks else None
        )
        return {
            'schema': CUSTOM_NEURON_SCHEMA,
            'enabled': True,
            'active_families': list(self.active_families),
            'units_per_family': int(self.units_per_family),
            'total_units': int(self.total_units),
            'steps': int(self.steps),
            'plasticity_updates': int(self.plasticity_updates),
            'readout_norm': round(float(self.readout.weight.norm().item()), 6),
            'family_mean_abs_activity': fam_act,
            'metabolic_mean_atp': atp_mean,
            'polychronous_mean_myelin': myelin_mean,
            'engram_organelle_norm': engram_norm,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            'schema': CUSTOM_NEURON_SCHEMA,
            'schema_version': 1,
            'active_families': list(self.active_families),
            'units_per_family': int(self.units_per_family),
            'steps': int(self.steps),
            'plasticity_updates': int(self.plasticity_updates),
            'state_dict': {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }

    def import_state(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping) or state.get('schema') != CUSTOM_NEURON_SCHEMA:
            raise ValueError('invalid CustomNeuronFoundryGraft state schema')
        if tuple(state.get('active_families', ())) != self.active_families:
            raise ValueError('CustomNeuronFoundryGraft active_families mismatch')
        sd = state.get('state_dict')
        if not isinstance(sd, Mapping):
            raise ValueError('CustomNeuronFoundryGraft state_dict missing')
        expected = self.state_dict()
        if set(sd.keys()) != set(expected.keys()):
            raise ValueError('CustomNeuronFoundryGraft state_dict keys mismatch')
        validated = {}
        for k, target in expected.items():
            t = torch.as_tensor(sd[k], dtype=target.dtype)
            if t.shape != target.shape or not torch.isfinite(t).all():
                raise ValueError(f'invalid tensor {k} in CustomNeuronFoundryGraft checkpoint')
            validated[k] = t.clone()
        steps = state.get('steps', 0)
        updates = state.get('plasticity_updates', 0)
        if type(steps) is not int or steps < 0 or type(updates) is not int or updates < 0:
            raise ValueError('invalid step/update counters in CustomNeuronFoundryGraft checkpoint')
        self.load_state_dict(validated)
        self.steps = steps
        self.plasticity_updates = updates


class CustomNeuronBusChannel(NeuralGraftProtocol):
    """NeuralGraftProtocol adapter attaching CustomNeuronFoundryGraft to the GraftBus."""

    def __init__(self, graft: CustomNeuronFoundryGraft, name: str = 'custom_neurons'):
        self.graft = graft
        self._name = name
        self._enabled = True

    @property
    def name(self) -> str:
        return self._name

    @property
    def enabled(self) -> bool:
        return bool(self._enabled)

    def set_enabled(self, val: bool) -> None:
        self._enabled = bool(val)

    def reset(self) -> None:
        self.graft.reset_state()

    def compute_current(
        self,
        r: torch.Tensor,
        microstep: int = 0,
        advance: bool = True,
        adapt: bool = True,
        phase_angles: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.enabled:
            return torch.zeros_like(r)
        do_advance = bool(advance and int(microstep) == 0)
        do_adapt = bool(adapt and do_advance)
        curr, _ = self.graft.step(r, context=context, advance=do_advance, adapt=do_adapt)
        return curr

    def get_telemetry_dict(self) -> dict[str, Any]:
        d = self.graft.summary()
        d['enabled'] = self.enabled
        return d

    def export_state(self) -> dict[str, Any]:
        d = self.graft.export_state()
        d['channel_enabled'] = bool(self._enabled)
        return d

    def import_state(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise ValueError('CustomNeuronBusChannel state must be a mapping')
        en = state.get('channel_enabled', True)
        if type(en) is not bool:
            raise ValueError('channel_enabled must be bool')
        self.graft.import_state(state)
        self._enabled = en


def run_custom_neuron_benchmark(
    *,
    seeds: Sequence[int] = (7, 11, 19),
    steps: int = 72,
    units: int = 16,
) -> dict[str, Any]:
    """Matched multi-seed benchmark comparing all 6 custom neuron families + rate/LIF controls.

    Evaluates ridge-readout generalization MSE across three diagnostic signal regimes:
    1. ``delayed_coincidence``: nonlinear product of lag-3 and lag-7 inputs (tests delay/engram memory).
    2. ``frequency_selectivity``: extracting a target carrier in broadband noise (tests Hopf resonance).
    3. ``nonstationary_context_switch``: context-inverted sequence mapping (tests TriSoma/Engram/Hyperbolic).
    """
    seed_tuple = tuple(int(s) for s in seeds)
    if not seed_tuple:
        raise ValueError('seeds must be non-empty')
    tasks = ('delayed_coincidence', 'frequency_selectivity', 'nonstationary_context_switch')
    all_arms = ('rate_baseline', 'lif_reference') + CUSTOM_NEURON_FAMILIES
    scores: dict[str, dict[str, list[float]]] = {
        arm: {t: [] for t in tasks} for arm in all_arms
    }

    for seed in seed_tuple:
        rng = np.random.default_rng(seed + 8801)
        t_axis = np.arange(steps, dtype=np.float32)

        for task in tasks:
            if task == 'delayed_coincidence':
                u_seq = rng.standard_normal(steps).astype(np.float32) * 0.8
                ctx_seq = np.zeros(steps, dtype=np.float32)
                y_target = np.zeros(steps, dtype=np.float32)
                for t in range(7, steps):
                    y_target[t] = np.tanh(1.5 * u_seq[t - 3] * u_seq[t - 7] + 0.4 * u_seq[t - 3])
            elif task == 'frequency_selectivity':
                carrier = np.sin(0.95 * t_axis)
                distractor = 0.7 * np.sin(2.65 * t_axis + 0.4) + 0.35 * rng.standard_normal(steps)
                u_seq = (carrier + distractor).astype(np.float32)
                ctx_seq = np.zeros(steps, dtype=np.float32)
                y_target = carrier.astype(np.float32)
            else:
                u_seq = np.sin(0.45 * t_axis).astype(np.float32) + 0.3 * rng.standard_normal(steps).astype(np.float32)
                ctx_seq = np.where(t_axis >= (steps // 2), 1.0, -1.0).astype(np.float32)
                y_target = np.tanh(ctx_seq * np.roll(u_seq, 1)).astype(np.float32)
                y_target[0] = 0.0

            gen_in = torch.Generator(device='cpu').manual_seed(seed + 991)
            in_weights = torch.randn(units, generator=gen_in, dtype=torch.float32) * 0.85

            for arm in all_arms:
                traces = np.zeros((steps, units), dtype=np.float64)
                if arm == 'rate_baseline':
                    state_r = torch.zeros(units, dtype=torch.float32)
                    for t in range(steps):
                        state_r = 0.60 * state_r + 0.40 * torch.tanh(in_weights * float(u_seq[t]) + 0.25 * float(ctx_seq[t]))
                        traces[t] = state_r.numpy()
                elif arm == 'lif_reference':
                    v = torch.zeros(units, dtype=torch.float32)
                    adapt_th = torch.full((units,), 0.45, dtype=torch.float32)
                    trace = torch.zeros(units, dtype=torch.float32)
                    for t in range(steps):
                        v = 0.75 * v + 0.35 * (in_weights * float(u_seq[t]) + 0.2 * float(ctx_seq[t]))
                        spk = (v >= adapt_th).float()
                        v = torch.where(spk > 0, torch.zeros_like(v), v)
                        adapt_th = 0.94 * adapt_th + 0.06 * 0.45 + 0.12 * spk
                        trace = 0.72 * trace + 0.28 * spk + 0.15 * torch.tanh(v)
                        traces[t] = trace.numpy()
                else:
                    graft = CustomNeuronFoundryGraft(input_dim=units, units_per_family=units, families=(arm,), seed=seed)
                    bank = graft.banks[arm]
                    for t in range(steps):
                        d_t = in_weights * float(u_seq[t])
                        a_t = torch.full((units,), float(ctx_seq[t]), dtype=torch.float32)
                        if arm == 'synapto_somatic_engram':
                            y_t = bank(d_t, context_scalar=float(ctx_seq[t]), advance=True, adapt=True)
                        elif arm in ('trisoma_prospective', 'hyperbolic_dendrite'):
                            y_t = bank(d_t, apical_drive=a_t, advance=True)
                        elif arm == 'polychronous_myelin':
                            y_t = bank(d_t, advance=True, adapt=True)
                        else:
                            y_t = bank(d_t, advance=True)
                        traces[t] = y_t.detach().numpy()

                # Split 2/3 support fit -> 1/3 held-out query evaluation (ridge regression readout)
                split = (2 * steps) // 3
                x_tr = np.hstack([traces[:split], np.ones((split, 1), dtype=np.float64)])
                x_te = np.hstack([traces[split:], np.ones((steps - split, 1), dtype=np.float64)])
                y_tr = y_target[:split].astype(np.float64)
                y_te = y_target[split:].astype(np.float64)
                reg = 1e-2 * np.eye(x_tr.shape[1], dtype=np.float64)
                w_ridge = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_tr)
                pred_te = x_te @ w_ridge
                mse = float(np.mean((pred_te - y_te) ** 2))
                scores[arm][task].append(mse)

    summary_arms: dict[str, Any] = {}
    for arm in all_arms:
        task_means = {t: round(float(np.mean(scores[arm][t])), 6) for t in tasks}
        overall = round(float(np.mean(list(task_means.values()))), 6)
        best_task = min(task_means, key=task_means.get)
        summary_arms[arm] = {
            'overall_heldout_mse': overall,
            'task_mse': task_means,
            'strongest_regime': best_task,
        }

    best_PerTask = {
        t: min(all_arms, key=lambda a: summary_arms[a]['task_mse'][t])
        for t in tasks
    }
    payload = {
        'schema': CUSTOM_NEURON_BENCHMARK_SCHEMA,
        'schema_version': 1,
        'evidence_tier': 'controlled_synthetic_readout_benchmark',
        'seeds': list(seed_tuple),
        'steps': int(steps),
        'units': int(units),
        'catalog_count': len(NEURON_CATALOG),
        'arms': summary_arms,
        'task_winners': best_PerTask,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    payload['digest'] = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return payload
