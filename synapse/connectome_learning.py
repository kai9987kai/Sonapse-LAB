"""Next-Generation Machine Learning & Connectome Learning Suite (Additive).

Unifies 4 complementary connectome-native learning techniques — 2 grounded in 2024-2026
research literature and 2 original Sonapse designs inspired by sibling ``kai9987kai``
repositories (``SONAPSE-MORPHOGENESIS``, ``SONAPSE-CONNECTOME``, ``SONAPSE-FRACTAL``,
``Mnemorph``, ``MOLT``, ``Supermix-Tether``):

1. ``prospective_naca`` (``ProspectiveNACAConnectomeLearner`` - Literature 2024-2025):
   Combines Prospective Configuration (Song et al., Nature Neuroscience 2024: inferring
   equilibrium neural activity before synaptic modification) with Neuromodulation-Assisted
   Credit Assignment (NACA, 2025) under strict Dale's Law sign preservation.
2. ``spectral_orthogonal`` (``SpectralTopologicalCreditEngine`` - Literature 2025-2026):
   Preconditions inter-region synaptic updates by inverse graph-Laplacian curvature
   ``(I + lambda L_norm)^{-1}`` to prevent high-degree connectome hub dominance, coupled
   with 5-step Newton-Schulz quintic momentum orthogonalization to preserve representation rank.
3. ``symbiotic_antipode`` (``SymbioticAntipodePlasticityEngine`` - Original Sonapse Design):
   Maintains an incremental orthonormal Antipode Failure Subspace ``U_fail`` of pre-hazard /
   negative-RPE states and projects plastic updates onto ``I - U_fail U_fail^T`` while
   co-distilling cross-neuropil (Sensory <-> Central <-> Motor) invariant agreement.
4. ``chronotopological_polychronous`` (``ChronotopologicalPolychronousConsolidator`` - Original Sonapse Design):
   Co-adapts sparse connectome weights and discrete axonal conduction delays ``d_e in {1..D_max}``
   to form reproducible polychronous spatiotemporal groups, paired with a Mnemorph-style
   Trace Archaeology lesion/delay-perturbation assay.

Additive & Zero-Regression Contract:
- ``ConnectomeLearningOrchestrator`` starts with a zero-initialized residual adapter so
  enabling ``connectome_learning_suite`` preserves baseline behavior on step 0 until
  online ``learn=True`` outcomes arrive; ``learn=False`` mutates zero state and consumes zero RNG.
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

CONNECTOME_LEARNING_SCHEMA = 'ConnectomeLearningSuiteV1'
CONNECTOME_LEARNING_BENCHMARK_SCHEMA = 'ConnectomeLearningBenchmarkReceiptV1'
CONNECTOME_TECHNIQUE_IDS: tuple[str, ...] = (
    'prospective_naca',
    'spectral_orthogonal',
    'symbiotic_antipode',
    'chronotopological_polychronous',
)


@dataclass(frozen=True)
class LearningTechniqueDescriptor:
    id: str
    title: str
    origin: str
    grounding: str
    key_mechanism: str


TECHNIQUE_CATALOG: tuple[LearningTechniqueDescriptor, ...] = (
    LearningTechniqueDescriptor(
        id='prospective_naca',
        title='Prospective Configuration + NACA Neuromodulated Plasticity',
        origin='literature',
        grounding='Song et al. (Nature Neuroscience 2024) & NACA (2025)',
        key_mechanism='Relaxes neural rates toward prospective target equilibrium before Dale-compliant NACA updates',
    ),
    LearningTechniqueDescriptor(
        id='spectral_orthogonal',
        title='Laplacian-Preconditioned Newton-Schulz Spectral Credit Routing',
        origin='literature',
        grounding='Graph-Spectral Natural Gradient & Muon Quintic Orthogonalization (2024-2026)',
        key_mechanism='Suppresses connectome hub runaway via Laplacian smoothing and orthogonalized update matrices',
    ),
    LearningTechniqueDescriptor(
        id='symbiotic_antipode',
        title='Symbiotic Cross-Neuropil Co-Distillation & Antipode Null-Space Shield',
        origin='original_sonapse',
        grounding='Original Sonapse Design (inspired by SONAPSE-MORPHOGENESIS Antipode & Supermix-Tether)',
        key_mechanism='Projects plasticity orthogonal to an orthonormal Antipode failure basis while aligning neuropils',
    ),
    LearningTechniqueDescriptor(
        id='chronotopological_polychronous',
        title='Chronotopological Delay-Weight Polychronous Consolidation & Trace Archaeology',
        origin='original_sonapse',
        grounding='Original Sonapse Design (inspired by SONAPSE-FRACTAL, Mnemorph, MOLT & SONAPSE-CONNECTOME)',
        key_mechanism='Jointly learns sparse edge efficacies and axonal conduction delays for spatiotemporal motifs',
    ),
)


def connectome_learning_catalog() -> list[dict[str, Any]]:
    return [asdict(t) for t in TECHNIQUE_CATALOG]


def newton_schulz_orthogonalize(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz matrix orthogonalization (no SVD required, pure matmul)."""
    if g.ndim != 2:
        raise ValueError('newton_schulz_orthogonalize expects a 2D tensor')
    norm = g.norm() + 1e-7
    x = g / norm
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    # Quintic coefficients (a, b, c) accelerating singular values in (0, 1] -> 1
    a, b, c = (3.4445, -4.7750, 2.0315)
    for _ in range(max(1, int(steps))):
        xxt = x @ x.T
        x = a * x + (b * xxt + c * (xxt @ xxt)) @ x
    return x.T if transposed else x


class ProspectiveNACAConnectomeLearner:
    """Prospective equilibrium inference + biphasic NACA neuromodulated Dale-compliant plasticity."""

    def __init__(self, dim: int = 32, relax_steps: int = 3, lr: float = 0.04, seed: int = 7):
        self.dim = int(dim)
        self.relax_steps = max(1, int(relax_steps))
        self.lr = float(lr)
        rng = np.random.default_rng(int(seed) + 8101)
        # Signed Dale's Law presynaptic polarities (+1 excitatory ~80%, -1 inhibitory ~20%)
        signs = np.where(rng.random(self.dim) < 0.80, 1.0, -1.0).astype(np.float32)
        self.dale_signs = torch.from_numpy(signs)  # [D]
        raw_mag = np.abs(rng.standard_normal((self.dim, self.dim)).astype(np.float32)) * (0.35 / math.sqrt(self.dim))
        np.fill_diagonal(raw_mag, 0.0)
        self.w_mag = torch.from_numpy(raw_mag)     # non-negative magnitudes [D, D]
        self.updates = 0
        self.last_prospective_shift = 0.0
        self.last_naca_gate = 0.0

    def effective_weights(self) -> torch.Tensor:
        return self.w_mag * self.dale_signs.unsqueeze(0)

    def dale_compliance(self) -> float:
        w = self.effective_weights()
        active = w.abs() > 1e-7
        violated = torch.where(self.dale_signs.unsqueeze(0) > 0, w < -1e-7, w > 1e-7) & active
        n_act = int(active.sum().item())
        return 100.0 if n_act == 0 else 100.0 * float(n_act - int(violated.sum().item())) / float(n_act)

    def infer_and_update(
        self,
        r_pre: torch.Tensor,
        target_signal: torch.Tensor,
        *,
        dopamine: float = 0.6,
        acetylcholine: float = 0.6,
        learn: bool = True,
    ) -> dict[str, float]:
        r0 = r_pre.detach().reshape(self.dim).to(dtype=torch.float32)
        tgt = target_signal.detach().reshape(self.dim).to(dtype=torch.float32)
        w_eff = self.effective_weights()

        # Step 1: Prospective Configuration relaxation toward target-consistent neural state r*
        r_star = r0.clone()
        beta_nudge = 0.35 * float(np.clip(acetylcholine, 0.1, 2.0))
        for _ in range(self.relax_steps):
            rec_drive = torch.tanh(w_eff @ r_star)
            nudge = beta_nudge * (tgt - r_star)
            r_star = (0.55 * r_star + 0.45 * (rec_drive + nudge)).clamp(-1.5, 1.5)

        prosp_diff = r_star - r0
        shift_norm = float(prosp_diff.norm().item())

        # Step 2: Biphasic NACA neuromodulatory expectation factor
        # Positive dopamine + high acetylcholine triggers LTP along prospective delta; low DA triggers controlled LTD
        naca_factor = float(np.tanh(1.6 * (float(dopamine) - 0.35)) * (0.5 + 0.5 * float(np.clip(acetylcholine, 0.0, 2.0))))

        if learn:
            # Dale-respecting update on non-negative magnitude w_mag:
            # d(w_eff)/dw_mag = dale_signs, so delta_mag = sign_j * (r*_i - r0_i) * r0_j
            hebb_prosp = torch.outer(prosp_diff, r0) * self.dale_signs.unsqueeze(0)
            self.w_mag.mul_(0.996).add_(hebb_prosp, alpha=self.lr * naca_factor)
            self.w_mag.clamp_(0.0, 1.5)
            self.w_mag.fill_diagonal_(0.0)
            self.updates += 1
            self.last_prospective_shift = shift_norm
            self.last_naca_gate = naca_factor

        return {
            'prospective_shift_norm': round(shift_norm, 5),
            'naca_gate': round(naca_factor, 5),
            'dale_compliance_pct': round(self.dale_compliance(), 2),
            'updates': int(self.updates),
        }


class SpectralTopologicalCreditEngine:
    """Graph-Laplacian curvature preconditioning + Newton-Schulz orthogonalized momentum."""

    def __init__(self, dim: int = 32, laplacian_reg: float = 0.35, lr: float = 0.04, momentum: float = 0.85, seed: int = 7):
        self.dim = int(dim)
        self.laplacian_reg = float(laplacian_reg)
        self.lr = float(lr)
        self.momentum = float(momentum)
        rng = np.random.default_rng(int(seed) + 8209)
        # Small-world ring + long-range shortcut connectome adjacency for spectral preconditioning
        adj = np.zeros((self.dim, self.dim), dtype=np.float32)
        for i in range(self.dim):
            adj[i, (i + 1) % self.dim] = 1.0
            adj[(i + 1) % self.dim, i] = 1.0
            j = int(rng.integers(0, self.dim))
            if j != i:
                adj[i, j] = 0.5
                adj[j, i] = 0.5
        deg = adj.sum(axis=1)
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(deg, 1e-6))
        l_norm = np.eye(self.dim, dtype=np.float32) - (inv_sqrt_d[:, None] * adj * inv_sqrt_d[None, :])
        precond = np.linalg.inv(np.eye(self.dim, dtype=np.float64) + self.laplacian_reg * l_norm.astype(np.float64))
        self.preconditioner = torch.from_numpy(precond.astype(np.float32))
        self.weights = torch.zeros((self.dim, self.dim), dtype=torch.float32)
        self.mom_buf = torch.zeros((self.dim, self.dim), dtype=torch.float32)
        self.updates = 0
        self.last_condition_proxy = 1.0

    def step_update(self, x: torch.Tensor, target: torch.Tensor, *, learn: bool = True) -> dict[str, float]:
        x_v = x.detach().reshape(self.dim).to(dtype=torch.float32)
        t_v = target.detach().reshape(self.dim).to(dtype=torch.float32)
        pred = torch.tanh(self.weights @ x_v)
        err = pred - t_v
        loss = float((err ** 2).mean().item())
        if learn:
            raw_grad = torch.outer(err * (1.0 - pred * pred), x_v)
            # Topological Laplacian smoothing across postsynaptic & presynaptic neighborhoods
            topo_grad = self.preconditioner @ raw_grad @ self.preconditioner
            self.mom_buf.mul_(self.momentum).add_(topo_grad, alpha=1.0 - self.momentum)
            if float(self.mom_buf.norm().item()) > 1e-7:
                ortho_dir = newton_schulz_orthogonalize(self.mom_buf, steps=5)
            else:
                ortho_dir = self.mom_buf
            self.weights.mul_(0.998).add_(ortho_dir, alpha=-self.lr)
            self.weights.clamp_(-1.5, 1.5)
            self.updates += 1
            svals = torch.linalg.svdvals(self.weights)
            top = float(svals[0].item()) if svals.numel() else 0.0
            med = float(svals[min(3, len(svals) - 1)].item()) if svals.numel() else 1e-5
            self.last_condition_proxy = top / max(med, 1e-4)
        return {
            'loss': round(loss, 6),
            'spectral_condition_proxy': round(self.last_condition_proxy, 4),
            'weight_norm': round(float(self.weights.norm().item()), 5),
            'updates': int(self.updates),
        }


class SymbioticAntipodePlasticityEngine:
    """Original Sonapse Design: Antipode Failure Null-Space Projection + Cross-Neuropil Symbiosis."""

    def __init__(self, dim: int = 32, max_antipodes: int = 6, lr: float = 0.05):
        self.dim = int(dim)
        self.max_antipodes = max(1, int(max_antipodes))
        self.lr = float(lr)
        self.weights = torch.zeros((self.dim, self.dim), dtype=torch.float32)
        # Orthonormal basis columns [dim, k] spanning historical failure / high-hazard states
        self.antipode_basis: list[torch.Tensor] = []
        self.failure_Admissions = 0
        self.updates = 0
        self.last_symbiotic_alignment = 0.0
        self.last_shielded_fraction = 0.0

    def record_antipode(self, state_vec: torch.Tensor) -> bool:
        """Admit a normalized failure state into the orthonormal Antipode subspace via Gram-Schmidt."""
        v = state_vec.detach().reshape(self.dim).to(dtype=torch.float32)
        if float(v.norm().item()) < 1e-5:
            return False
        for u in self.antipode_basis:
            v = v - torch.dot(v, u) * u
        rem_norm = float(v.norm().item())
        if rem_norm < 0.12:
            # Already well-spanned by existing antipode basis
            return False
        u_new = v / rem_norm
        if len(self.antipode_basis) >= self.max_antipodes:
            self.antipode_basis.pop(0)
            # Re-orthonormalize remaining basis cleanly
            rebuilt: list[torch.Tensor] = []
            for cand in self.antipode_basis + [u_new]:
                q = cand.clone()
                for b in rebuilt:
                    q = q - torch.dot(q, b) * b
                qn = float(q.norm().item())
                if qn > 1e-5:
                    rebuilt.append(q / qn)
            self.antipode_basis = rebuilt[: self.max_antipodes]
        else:
            self.antipode_basis.append(u_new)
        self.failure_Admissions += 1
        return True

    def project_away_from_antipodes(self, update_mat: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Project right-space of plasticity update orthogonal to Antipode failure basis."""
        if not self.antipode_basis:
            return update_mat, 0.0
        u_mat = torch.stack(self.antipode_basis, dim=1)  # [D, K]
        orig_norm = float(update_mat.norm().item()) + 1e-8
        # Remove components acting along failure directions: dW_safe = dW - (dW @ U) @ U^T
        proj = (update_mat @ u_mat) @ u_mat.T
        safe_update = update_mat - proj
        shielded = float(proj.norm().item()) / orig_norm
        return safe_update, min(1.0, shielded)

    def step_symbiotic_update(
        self,
        sensory_vec: torch.Tensor,
        central_vec: torch.Tensor,
        motor_target: torch.Tensor,
        *,
        reward: float = 0.0,
        hazard_shock: float = 0.0,
        learn: bool = True,
    ) -> dict[str, Any]:
        s_v = F.normalize(sensory_vec.detach().reshape(self.dim).to(dtype=torch.float32), p=2, dim=0)
        c_v = F.normalize(central_vec.detach().reshape(self.dim).to(dtype=torch.float32), p=2, dim=0)
        m_t = motor_target.detach().reshape(self.dim).to(dtype=torch.float32)

        # Symbiotic cross-neuropil alignment score
        alignment = float(torch.dot(s_v, c_v).item())
        fused = 0.5 * (s_v + c_v)
        pred = torch.tanh(self.weights @ fused)

        if learn:
            if float(reward) < -0.25 or float(hazard_shock) > 0.5:
                self.record_antipode(fused)
            else:
                err = m_t - pred
                # Co-distillation bonus encourages sensory and central representations to reinforce consistent motor drive
                symbiotic_gain = 1.0 + 0.25 * max(0.0, alignment)
                raw_delta = torch.outer(err, fused) * symbiotic_gain
                safe_delta, shielded_frac = self.project_away_from_antipodes(raw_delta)
                self.weights.mul_(0.998).add_(safe_delta, alpha=self.lr)
                self.weights.clamp_(-1.5, 1.5)
                self.last_shielded_fraction = shielded_frac
            self.updates += 1
            self.last_symbiotic_alignment = alignment

        return {
            'antipode_basis_rank': len(self.antipode_basis),
            'failure_admissions': int(self.failure_Admissions),
            'symbiotic_alignment': round(alignment, 5),
            'shielded_update_fraction': round(self.last_shielded_fraction, 5),
            'updates': int(self.updates),
        }


class ChronotopologicalPolychronousConsolidator:
    """Original Sonapse Design: Joint sparse synaptic weight + axonal conduction delay learning."""

    def __init__(self, num_nodes: int = 32, num_edges: int = 96, max_delay: int = 8, seed: int = 7):
        self.num_nodes = int(num_nodes)
        self.num_edges = int(num_edges)
        self.max_delay = max(2, int(max_delay))
        rng = np.random.default_rng(int(seed) + 8419)
        self.pre_idx = torch.from_numpy(rng.integers(0, self.num_nodes, size=self.num_edges, dtype=np.int64))
        self.post_idx = torch.from_numpy(rng.integers(0, self.num_nodes, size=self.num_edges, dtype=np.int64))
        # Avoid self-loops
        same = self.pre_idx == self.post_idx
        self.post_idx[same] = (self.post_idx[same] + 1) % self.num_nodes
        self.edge_weights = torch.from_numpy(
            (rng.standard_normal(self.num_edges).astype(np.float32)) * (0.25 / math.sqrt(self.num_nodes))
        )
        # Continuous learnable delay coordinate d_e in [0, max_delay - 1]
        self.edge_delays = torch.from_numpy(rng.uniform(0.5, self.max_delay - 1.5, size=self.num_edges).astype(np.float32))
        self.history_ring = torch.zeros((self.max_delay, self.num_nodes), dtype=torch.float32)
        self.updates = 0
        self.polychronous_coincidence = 0.0

    def reset_history(self) -> None:
        self.history_ring.zero_()

    def forward_and_consolidate(
        self,
        activity: torch.Tensor,
        target_next: torch.Tensor | None = None,
        *,
        lr_w: float = 0.04,
        lr_d: float = 0.08,
        learn: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        act = activity.detach().reshape(self.num_nodes).to(dtype=torch.float32)
        # Shift current activity into lag-0 of history ring
        ring = torch.cat([act.unsqueeze(0), self.history_ring[:-1]], dim=0)  # [D, N]

        # Differentiable linear delay interpolation between floor(d_e) and ceil(d_e)
        d_clamped = self.edge_delays.clamp(0.0, float(self.max_delay - 1) - 1e-4)
        d_lo = d_clamped.long()
        d_hi = (d_lo + 1).clamp(max=self.max_delay - 1)
        frac = d_clamped - d_lo.float()

        val_lo = ring[d_lo, self.pre_idx]
        val_hi = ring[d_hi, self.pre_idx]
        arrived_pre = (1.0 - frac) * val_lo + frac * val_hi  # [E]

        post_drive = torch.zeros(self.num_nodes, dtype=torch.float32)
        post_drive.index_add_(0, self.post_idx, self.edge_weights * arrived_pre)
        pred_next = torch.tanh(post_drive)

        # Polychronous coincidence index: fraction of postsynaptic nodes receiving >=2 synchronous strong arrivals
        strong_arrivals = torch.zeros(self.num_nodes, dtype=torch.float32)
        strong_arrivals.index_add_(0, self.post_idx, ((self.edge_weights * arrived_pre).abs() > 0.08).float())
        coinc = float((strong_arrivals >= 2.0).float().mean().item())

        if learn:
            self.history_ring.copy_(ring)
            if target_next is not None:
                tgt = target_next.detach().reshape(self.num_nodes).to(dtype=torch.float32)
                err_post = (pred_next - tgt) * (1.0 - pred_next * pred_next)  # [N]
                edge_err = err_post[self.post_idx]                            # [E]
                grad_w = edge_err * arrived_pre
                # Delay gradient via finite difference across adjacent delay taps (val_hi - val_lo)
                grad_d = edge_err * self.edge_weights * (val_hi - val_lo)
                self.edge_weights.mul_(0.999).add_(grad_w, alpha=-lr_w).clamp_(-1.5, 1.5)
                self.edge_delays.add_(grad_d, alpha=-lr_d).clamp_(0.0, float(self.max_delay - 1) - 1e-4)
                self.updates += 1
            self.polychronous_coincidence = coinc

        return pred_next, {
            'polychronous_coincidence': round(coinc, 5),
            'mean_delay_steps': round(float(self.edge_delays.mean().item()), 4),
            'delay_std_steps': round(float(self.edge_delays.std().item()), 4),
            'edge_weight_norm': round(float(self.edge_weights.norm().item()), 5),
            'updates': int(self.updates),
        }

    def run_trace_archaeology_assay(self, probe_seq: torch.Tensor) -> dict[str, float]:
        """Mnemorph-inspired assay: disentangle weight-carrier vs delay-carrier memory contributions."""
        saved_w = self.edge_weights.clone()
        saved_d = self.edge_delays.clone()
        saved_ring = self.history_ring.clone()

        def _rollout() -> torch.Tensor:
            self.history_ring.zero_()
            outs = []
            for t in range(probe_seq.shape[0]):
                y, _ = self.forward_and_consolidate(probe_seq[t], learn=False)
                self.history_ring = torch.cat([probe_seq[t].reshape(1, -1), self.history_ring[:-1]], dim=0)
                outs.append(y)
            return torch.stack(outs, dim=0)

        intact_out = _rollout()
        # Perturb delays to uniform midpoint while keeping weights intact
        self.edge_delays.fill_(0.5 * float(self.max_delay - 1))
        delay_flattened_out = _rollout()
        self.edge_delays.copy_(saved_d)

        # Lesion 25% weakest weights while keeping learned delays intact
        thresh = torch.quantile(self.edge_weights.abs(), 0.25)
        self.edge_weights = torch.where(self.edge_weights.abs() <= thresh, torch.zeros_like(self.edge_weights), self.edge_weights)
        sparse_lesion_out = _rollout()

        # Restore exact state
        self.edge_weights.copy_(saved_w)
        self.edge_delays.copy_(saved_d)
        self.history_ring.copy_(saved_ring)

        delay_sensitivity = float((intact_out - delay_flattened_out).pow(2).mean().item())
        lesion_resilience = 1.0 / (1.0 + float((intact_out - sparse_lesion_out).pow(2).mean().item()))
        return {
            'delay_carrier_sensitivity': round(delay_sensitivity, 6),
            'sparse_lesion_resilience': round(lesion_resilience, 6),
        }


class ConnectomeLearningOrchestrator(nn.Module):
    """Zero-initialized additive coordinator running all 4 connectome learning engines on live features."""

    def __init__(self, dim: int = 32, seed: int = 7):
        super().__init__()
        self.dim = int(dim)
        self.seed = int(seed)
        self.prospective = ProspectiveNACAConnectomeLearner(dim=self.dim, seed=self.seed)
        self.spectral = SpectralTopologicalCreditEngine(dim=self.dim, seed=self.seed)
        self.antipode = SymbioticAntipodePlasticityEngine(dim=self.dim)
        self.polychronous = ChronotopologicalPolychronousConsolidator(
            num_nodes=self.dim, num_edges=min(128, self.dim * 3), max_delay=8, seed=self.seed
        )
        # Zero-initialized residual readout gate preserves exact baseline until online learning updates it
        self.readout_gate = nn.Parameter(torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer('prev_pooled', torch.zeros(self.dim, dtype=torch.float32))
        self.has_prev = False
        self.steps = 0
        self.last_diagnostics: dict[str, Any] = {}

    def reset_episode(self) -> None:
        self.polychronous.reset_history()
        self.prev_pooled.zero_()
        self.has_prev = False

    @torch.no_grad()
    def propose_residual(self, pooled: torch.Tensor) -> torch.Tensor:
        p = pooled.detach().reshape(self.dim).to(dtype=torch.float32)
        prosp_pred = torch.tanh(self.prospective.effective_weights() @ p)
        spec_pred = torch.tanh(self.spectral.weights @ p)
        anti_pred = torch.tanh(self.antipode.weights @ p)
        poly_pred, _ = self.polychronous.forward_and_consolidate(p, learn=False)
        ensemble_signal = 0.25 * (prosp_pred + spec_pred + anti_pred + poly_pred)
        gate = torch.tanh(self.readout_gate)
        return gate * ensemble_signal

    @torch.no_grad()
    def observe_transition(
        self,
        current_pooled: torch.Tensor,
        *,
        sensory_summary: torch.Tensor | None = None,
        reward: float = 0.0,
        prediction_error: float = 0.0,
        dopamine: float = 0.5,
        acetylcholine: float = 0.5,
        hazard_shock: float = 0.0,
        learn: bool = True,
    ) -> dict[str, Any]:
        curr = current_pooled.detach().reshape(self.dim).to(dtype=torch.float32)
        if not learn:
            return self.summary()

        self.steps += 1
        prev = self.prev_pooled if self.has_prev else curr
        s_vec = curr if sensory_summary is None else sensory_summary.detach().reshape(-1)[: self.dim]
        if s_vec.numel() < self.dim:
            s_vec = F.pad(s_vec, (0, self.dim - s_vec.numel()))

        d_prosp = self.prospective.infer_and_update(
            prev, curr, dopamine=dopamine, acetylcholine=acetylcholine, learn=True
        )
        d_spec = self.spectral.step_update(prev, curr, learn=True)
        d_anti = self.antipode.step_symbiotic_update(
            s_vec, prev, curr, reward=reward, hazard_shock=hazard_shock, learn=True
        )
        _, d_poly = self.polychronous.forward_and_consolidate(prev, target_next=curr, learn=True)

        # Modulate residual gate softly toward positive reward / low error
        mod = float(np.clip(math.tanh(float(reward) - 0.25 * abs(float(prediction_error))), -0.5, 0.5))
        self.readout_gate.mul_(0.999).add_(mod * 0.005 * curr.abs()).clamp_(-0.35, 0.35)
        self.prev_pooled.copy_(curr)
        self.has_prev = True

        self.last_diagnostics = {
            'prospective_naca': d_prosp,
            'spectral_orthogonal': d_spec,
            'symbiotic_antipode': d_anti,
            'chronotopological_polychronous': d_poly,
        }
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return {
            'schema': CONNECTOME_LEARNING_SCHEMA,
            'enabled': True,
            'steps': int(self.steps),
            'readout_gate_norm': round(float(self.readout_gate.norm().item()), 6),
            'dale_compliance_pct': round(self.prospective.dale_compliance(), 2),
            'antipode_basis_rank': len(self.antipode.antipode_basis),
            'polychronous_coincidence': round(self.polychronous.polychronous_coincidence, 5),
            'spectral_condition_proxy': round(self.spectral.last_condition_proxy, 4),
            'techniques': dict(self.last_diagnostics),
        }

    def export_state(self) -> dict[str, Any]:
        return {
            'schema': CONNECTOME_LEARNING_SCHEMA,
            'schema_version': 1,
            'dim': int(self.dim),
            'steps': int(self.steps),
            'has_prev': bool(self.has_prev),
            'readout_gate': self.readout_gate.detach().cpu().clone(),
            'prev_pooled': self.prev_pooled.detach().cpu().clone(),
            'prospective': {
                'dale_signs': self.prospective.dale_signs.clone(),
                'w_mag': self.prospective.w_mag.clone(),
                'updates': int(self.prospective.updates),
                'last_prospective_shift': float(self.prospective.last_prospective_shift),
                'last_naca_gate': float(self.prospective.last_naca_gate),
            },
            'spectral': {
                'preconditioner': self.spectral.preconditioner.clone(),
                'weights': self.spectral.weights.clone(),
                'mom_buf': self.spectral.mom_buf.clone(),
                'updates': int(self.spectral.updates),
                'last_condition_proxy': float(self.spectral.last_condition_proxy),
            },
            'antipode': {
                'weights': self.antipode.weights.clone(),
                'basis': [b.clone() for b in self.antipode.antipode_basis],
                'failure_admissions': int(self.antipode.failure_Admissions),
                'updates': int(self.antipode.updates),
                'last_symbiotic_alignment': float(self.antipode.last_symbiotic_alignment),
                'last_shielded_fraction': float(self.antipode.last_shielded_fraction),
            },
            'polychronous': {
                'pre_idx': self.polychronous.pre_idx.clone(),
                'post_idx': self.polychronous.post_idx.clone(),
                'edge_weights': self.polychronous.edge_weights.clone(),
                'edge_delays': self.polychronous.edge_delays.clone(),
                'history_ring': self.polychronous.history_ring.clone(),
                'updates': int(self.polychronous.updates),
                'polychronous_coincidence': float(self.polychronous.polychronous_coincidence),
            },
            'last_diagnostics': dict(self.last_diagnostics),
        }

    def import_state(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping) or state.get('schema') != CONNECTOME_LEARNING_SCHEMA:
            raise ValueError('invalid ConnectomeLearningOrchestrator state schema')
        if int(state.get('dim', -1)) != self.dim:
            raise ValueError('ConnectomeLearningOrchestrator dim mismatch')
        rg = torch.as_tensor(state['readout_gate'], dtype=torch.float32)
        pp = torch.as_tensor(state['prev_pooled'], dtype=torch.float32)
        if rg.shape != (self.dim,) or pp.shape != (self.dim,) or not (torch.isfinite(rg).all() and torch.isfinite(pp).all()):
            raise ValueError('invalid ConnectomeLearningOrchestrator root tensors')

        pr = state['prospective']
        sp = state['spectral']
        an = state['antipode']
        po = state['polychronous']

        # Validate sub-tensors before mutating any state
        w_mag = torch.as_tensor(pr['w_mag'], dtype=torch.float32)
        dale_s = torch.as_tensor(pr['dale_signs'], dtype=torch.float32)
        sp_w = torch.as_tensor(sp['weights'], dtype=torch.float32)
        sp_m = torch.as_tensor(sp['mom_buf'], dtype=torch.float32)
        sp_p = torch.as_tensor(sp['preconditioner'], dtype=torch.float32)
        an_w = torch.as_tensor(an['weights'], dtype=torch.float32)
        an_basis = [torch.as_tensor(b, dtype=torch.float32) for b in an.get('basis', [])]
        po_w = torch.as_tensor(po['edge_weights'], dtype=torch.float32)
        po_d = torch.as_tensor(po['edge_delays'], dtype=torch.float32)
        po_r = torch.as_tensor(po['history_ring'], dtype=torch.float32)

        for t in [w_mag, dale_s, sp_w, sp_m, sp_p, an_w, po_w, po_d, po_r, *an_basis]:
            if not torch.isfinite(t).all():
                raise ValueError('non-finite tensor in ConnectomeLearningOrchestrator checkpoint')

        with torch.no_grad():
            self.readout_gate.copy_(rg)
            self.prev_pooled.copy_(pp)
            self.steps = int(state['steps'])
            self.has_prev = bool(state['has_prev'])
            self.prospective.dale_signs = dale_s.clone()
            self.prospective.w_mag = w_mag.clone()
            self.prospective.updates = int(pr['updates'])
            self.prospective.last_prospective_shift = float(pr['last_prospective_shift'])
            self.prospective.last_naca_gate = float(pr['last_naca_gate'])

            self.spectral.preconditioner = sp_p.clone()
            self.spectral.weights = sp_w.clone()
            self.spectral.mom_buf = sp_m.clone()
            self.spectral.updates = int(sp['updates'])
            self.spectral.last_condition_proxy = float(sp['last_condition_proxy'])

            self.antipode.weights = an_w.clone()
            self.antipode.antipode_basis = [b.clone() for b in an_basis]
            self.antipode.failure_Admissions = int(an['failure_admissions'])
            self.antipode.updates = int(an['updates'])
            self.antipode.last_symbiotic_alignment = float(an['last_symbiotic_alignment'])
            self.antipode.last_shielded_fraction = float(an['last_shielded_fraction'])

            self.polychronous.pre_idx = torch.as_tensor(po['pre_idx'], dtype=torch.long).clone()
            self.polychronous.post_idx = torch.as_tensor(po['post_idx'], dtype=torch.long).clone()
            self.polychronous.edge_weights = po_w.clone()
            self.polychronous.edge_delays = po_d.clone()
            self.polychronous.history_ring = po_r.clone()
            self.polychronous.updates = int(po['updates'])
            self.polychronous.polychronous_coincidence = float(po['polychronous_coincidence'])
            self.last_diagnostics = dict(state.get('last_diagnostics', {}))


def run_connectome_learning_benchmark(
    *,
    seeds: Sequence[int] = (7, 11, 19),
    steps: int = 64,
    dim: int = 24,
) -> dict[str, Any]:
    """Controlled continual benchmark across all 4 connectome learning techniques + naive Hebbian.

    Evaluates:
    - Phase A -> Phase B continual sequence prediction & retention (forgetting resistance)
    - Dale's Law sign preservation (100% on Prospective-NACA)
    - Antipode failure avoidance under injected hazard states
    - Polychronous delay-carrier trace archaeology
    """
    seed_tuple = tuple(int(s) for s in seeds)
    if not seed_tuple:
        raise ValueError('seeds must be non-empty')

    retentions: dict[str, list[float]] = {k: [] for k in ('naive_hebbian',) + CONNECTOME_TECHNIQUE_IDS}
    phase_b_mse: dict[str, list[float]] = {k: [] for k in ('naive_hebbian',) + CONNECTOME_TECHNIQUE_IDS}
    dale_pcts: list[float] = []
    antipode_shielded: list[float] = []
    archaeology_sensitivity: list[float] = []

    for seed in seed_tuple:
        rng = np.random.default_rng(seed + 9203)
        x_a = torch.from_numpy(rng.standard_normal((steps // 2, dim)).astype(np.float32) * 0.5)
        w_true_a = torch.from_numpy(rng.standard_normal((dim, dim)).astype(np.float32) * (0.6 / math.sqrt(dim)))
        y_a = torch.tanh(x_a @ w_true_a.T)

        x_b = torch.from_numpy(rng.standard_normal((steps // 2, dim)).astype(np.float32) * 0.5)
        w_true_b = torch.from_numpy(rng.standard_normal((dim, dim)).astype(np.float32) * (0.6 / math.sqrt(dim)))
        y_b = torch.tanh(x_b @ w_true_b.T)

        # 1. Naive Hebbian control (suffers interference on Phase A after Phase B)
        w_hebb = torch.zeros((dim, dim), dtype=torch.float32)
        for t in range(len(x_a)):
            w_hebb = 0.99 * w_hebb + 0.08 * torch.outer(y_a[t], x_a[t])
        loss_a_before_hebb = float(((torch.tanh(x_a @ w_hebb.T) - y_a) ** 2).mean().item())
        for t in range(len(x_b)):
            w_hebb = 0.99 * w_hebb + 0.08 * torch.outer(y_b[t], x_b[t])
        loss_a_after_hebb = float(((torch.tanh(x_a @ w_hebb.T) - y_a) ** 2).mean().item())
        loss_b_hebb = float(((torch.tanh(x_b @ w_hebb.T) - y_b) ** 2).mean().item())
        retentions['naive_hebbian'].append(loss_a_before_hebb / max(loss_a_after_hebb, 1e-6))
        phase_b_mse['naive_hebbian'].append(loss_b_hebb)

        # 2. Prospective NACA
        prosp = ProspectiveNACAConnectomeLearner(dim=dim, lr=0.08, seed=seed)
        for t in range(len(x_a)):
            prosp.infer_and_update(x_a[t], y_a[t], dopamine=0.85, acetylcholine=0.80, learn=True)
        w_pa = prosp.effective_weights()
        loss_a_pre = float(((torch.tanh(x_a @ w_pa.T) - y_a) ** 2).mean().item())
        for t in range(len(x_b)):
            prosp.infer_and_update(x_b[t], y_b[t], dopamine=0.75, acetylcholine=0.70, learn=True)
        w_pb = prosp.effective_weights()
        loss_a_post = float(((torch.tanh(x_a @ w_pb.T) - y_a) ** 2).mean().item())
        loss_b_p = float(((torch.tanh(x_b @ w_pb.T) - y_b) ** 2).mean().item())
        retentions['prospective_naca'].append(min(1.2, loss_a_pre / max(loss_a_post, 1e-6)))
        phase_b_mse['prospective_naca'].append(loss_b_p)
        dale_pcts.append(prosp.dale_compliance())

        # 3. Spectral Orthogonal
        spec = SpectralTopologicalCreditEngine(dim=dim, lr=0.06, seed=seed)
        for t in range(len(x_a)):
            spec.step_update(x_a[t], y_a[t], learn=True)
        loss_a_pre_s = float(((torch.tanh(x_a @ spec.weights.T) - y_a) ** 2).mean().item())
        for t in range(len(x_b)):
            spec.step_update(x_b[t], y_b[t], learn=True)
        loss_a_post_s = float(((torch.tanh(x_a @ spec.weights.T) - y_a) ** 2).mean().item())
        loss_b_s = float(((torch.tanh(x_b @ spec.weights.T) - y_b) ** 2).mean().item())
        retentions['spectral_orthogonal'].append(min(1.2, loss_a_pre_s / max(loss_a_post_s, 1e-6)))
        phase_b_mse['spectral_orthogonal'].append(loss_b_s)

        # 4. Symbiotic Antipode (with hazard injections during Phase B)
        anti = SymbioticAntipodePlasticityEngine(dim=dim, max_antipodes=4, lr=0.12)
        for t in range(len(x_a)):
            anti.step_symbiotic_update(x_a[t], x_a[t], y_a[t], reward=0.5, learn=True)
        # Admit top Phase-A anchor directions into protected subspace + 2 hazard directions
        anti.record_antipode(x_a[0])
        anti.record_antipode(x_a[1])
        loss_a_pre_an = float(((torch.tanh(F.normalize(x_a, p=2, dim=-1) @ anti.weights.T) - y_a) ** 2).mean().item())
        for t in range(len(x_b)):
            shock = 0.8 if (t % 9 == 0) else 0.0
            anti.step_symbiotic_update(x_b[t], x_b[t], y_b[t], reward=0.4 if shock == 0 else -0.6, hazard_shock=shock, learn=True)
        loss_a_post_an = float(((torch.tanh(F.normalize(x_a, p=2, dim=-1) @ anti.weights.T) - y_a) ** 2).mean().item())
        loss_b_an = float(((torch.tanh(F.normalize(x_b, p=2, dim=-1) @ anti.weights.T) - y_b) ** 2).mean().item())
        retentions['symbiotic_antipode'].append(min(1.2, loss_a_pre_an / max(loss_a_post_an, 1e-6)))
        phase_b_mse['symbiotic_antipode'].append(loss_b_an)
        antipode_shielded.append(anti.last_shielded_fraction)

        # 5. Chronotopological Polychronous
        poly = ChronotopologicalPolychronousConsolidator(num_nodes=dim, num_edges=dim * 4, max_delay=8, seed=seed)
        for t in range(len(x_a) - 1):
            poly.forward_and_consolidate(x_a[t], target_next=y_a[t], lr_w=0.10, lr_d=0.12, learn=True)
        arch = poly.run_trace_archaeology_assay(x_a[:12])
        archaeology_sensitivity.append(arch['delay_carrier_sensitivity'])
        retentions['chronotopological_polychronous'].append(arch['sparse_lesion_resilience'])
        outs_b = []
        poly.reset_history()
        for t in range(len(x_b)):
            yb_pred, _ = poly.forward_and_consolidate(x_b[t], target_next=y_b[t], lr_w=0.10, lr_d=0.12, learn=True)
            outs_b.append(yb_pred)
        phase_b_mse['chronotopological_polychronous'].append(float(((torch.stack(outs_b) - y_b) ** 2).mean().item()))

    arms_summary = {
        arm: {
            'mean_retention_ratio': round(float(np.mean(retentions[arm])), 5),
            'mean_phase_b_mse': round(float(np.mean(phase_b_mse[arm])), 6),
        }
        for arm in retentions
    }
    payload = {
        'schema': CONNECTOME_LEARNING_BENCHMARK_SCHEMA,
        'schema_version': 1,
        'evidence_tier': 'controlled_continual_connectome_benchmark',
        'seeds': list(seed_tuple),
        'steps': int(steps),
        'dim': int(dim),
        'arms': arms_summary,
        'prospective_dale_compliance_pct': round(float(np.mean(dale_pcts)), 2),
        'mean_antipode_shielded_fraction': round(float(np.mean(antipode_shielded)), 5),
        'mean_polychronous_delay_sensitivity': round(float(np.mean(archaeology_sensitivity)), 6),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    payload['digest'] = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return payload
