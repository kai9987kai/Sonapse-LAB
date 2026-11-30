"""Graft-bus channel adapter and controlled associative benchmarks for UFWM v2."""
from __future__ import annotations

import hashlib
import json
import math
from time import perf_counter_ns
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..graft_bus import NeuralGraftProtocol
from .core import (
    UFWM_STATE_SCHEMA,
    UniversalFastWeightEngine,
    chunk_wy_gated_delta,
    sequential_gated_delta_reference,
)
from .spec import UFWM_MODES, UFWMSpecV1

UFWM_BENCHMARK_SCHEMA = 'UFWMBenchmarkReceiptV1'


class UFWMBusChannel(NeuralGraftProtocol):
    """Stateful NeuralGraftProtocol adapter integrating UFWM v2 onto the GraftBus."""

    def __init__(self, spec: UFWMSpecV1, input_dim: int, name: str = 'ufwm'):
        if not isinstance(spec, UFWMSpecV1):
            raise TypeError('spec must be a UFWMSpecV1')
        self.spec = spec
        self.engine = UniversalFastWeightEngine(input_dim=input_dim, output_dim=input_dim, spec=spec)
        self._name = name
        self._enabled = bool(spec.enabled)
        self._last_latency_ms = 0.0
        self._surprisal = 0.0
        self._dopamine = 0.5
        self._acetylcholine = 0.5
        self._astrocyte_ca = 0.1

    @property
    def name(self) -> str:
        return self._name

    @property
    def enabled(self) -> bool:
        return bool(self._enabled and self.spec.enabled)

    def set_enabled(self, value: bool) -> None:
        if type(value) is not bool:
            raise ValueError('enabled must be a boolean')
        self._enabled = value

    def set_neuromodulation(
        self,
        *,
        surprisal: float = 0.0,
        dopamine: float = 0.5,
        acetylcholine: float = 0.5,
        astrocyte_ca: float = 0.1,
    ) -> None:
        self._surprisal = float(surprisal)
        self._dopamine = float(dopamine)
        self._acetylcholine = float(acetylcholine)
        self._astrocyte_ca = float(astrocyte_ca)

    def observe_outcome(self, reward: float) -> None:
        self.engine.observe_outcome(reward)

    def reset(self) -> None:
        self.engine.reset_fast_weights()
        self._last_latency_ms = 0.0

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
        started = perf_counter_ns()
        # Advance and adapt once per macrostep (microstep == 0) to keep fast-weight clock aligned with agent ticks
        do_advance = bool(advance and int(microstep) == 0)
        do_adapt = bool(adapt and advance and int(microstep) == 0)
        current, _ = self.engine.step(
            r,
            context=context,
            surprisal=self._surprisal,
            dopamine=self._dopamine,
            acetylcholine=self._acetylcholine,
            astrocyte_ca=self._astrocyte_ca,
            advance=do_advance,
            adapt=do_adapt,
        )
        if do_advance:
            self._last_latency_ms = (perf_counter_ns() - started) / 1_000_000.0
        return current

    def get_telemetry_dict(self, include_timing: bool = False) -> dict[str, Any]:
        out = self.engine.summary()
        out['enabled'] = self.enabled
        out['observe_only'] = self.spec.observe_only
        out['spec_digest'] = self.spec.spec_digest
        if include_timing:
            out['latency_ms'] = round(self._last_latency_ms, 4)
        return out

    def export_state(self) -> dict[str, Any]:
        st = self.engine.export_state()
        st['channel_enabled'] = bool(self._enabled)
        return st

    def import_state(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise ValueError('UFWM channel state must be a mapping')
        ch_en = state.get('channel_enabled', True)
        if type(ch_en) is not bool:
            raise ValueError('channel_enabled must be a boolean')
        self.engine.import_state(state)
        self._enabled = ch_en


def verify_chunk_wy_equivalence(
    chunk_len: int = 24,
    key_dim: int = 16,
    value_dim: int = 16,
    seed: int = 17,
) -> dict[str, Any]:
    """Verify exact numerical agreement between parallel WY representation and sequential Gated DeltaNet."""
    gen = torch.Generator(device='cpu').manual_seed(int(seed) + 911)
    keys = torch.nn.functional.normalize(torch.randn((chunk_len, key_dim), generator=gen, dtype=torch.float32), p=2, dim=-1)
    values = torch.tanh(torch.randn((chunk_len, value_dim), generator=gen, dtype=torch.float32))
    betas = 0.05 + 0.35 * torch.rand(chunk_len, generator=gen, dtype=torch.float32)
    gammas = 0.85 + 0.14 * torch.rand(chunk_len, generator=gen, dtype=torch.float32)
    m0 = torch.randn((value_dim, key_dim), generator=gen, dtype=torch.float32) * 0.1

    wy_reads, wy_m = chunk_wy_gated_delta(keys, values, betas, gammas, m0=m0)
    seq_reads, seq_m = sequential_gated_delta_reference(keys, values, betas, gammas, m0=m0)

    read_max_diff = float((wy_reads - seq_reads).abs().max().item())
    state_max_diff = float((wy_m - seq_m).abs().max().item())
    passed = bool(read_max_diff < 1e-5 and state_max_diff < 1e-5)
    return {
        'chunk_len': int(chunk_len),
        'key_dim': int(key_dim),
        'value_dim': int(value_dim),
        'seed': int(seed),
        'read_max_abs_diff': read_max_diff,
        'final_state_max_abs_diff': state_max_diff,
        'equivalent': passed,
    }


def run_ufwm_benchmark(
    *,
    seeds: Sequence[int] = (7, 11, 19),
    steps: int = 64,
    vocab_size: int = 8,
    dim: int = 32,
) -> dict[str, Any]:
    """Controlled 6-arm associative recall & dynamic key-remapping benchmark across UFWM modes.

    Tests repeated exposure and non-stationary value remapping (where decoupled key-erase +
    surprise momentum allows clean overwriting without catastrophic interference, while
    scrambled-key control verifies genuine key-specific recall).
    """
    seed_tuple = tuple(int(s) for s in seeds)
    if not seed_tuple:
        raise ValueError('seeds must be non-empty')
    if type(steps) is not int or not 16 <= steps <= 2048:
        raise ValueError('steps must be in [16, 2048]')

    arms_out: dict[str, Any] = {}
    per_seed_losses: dict[str, list[float]] = {m: [] for m in UFWM_MODES}
    per_seed_remap_losses: dict[str, list[float]] = {m: [] for m in UFWM_MODES}

    for seed in seed_tuple:
        rng = np.random.default_rng(seed + 4001)
        # Construct deterministic cue patterns and initial + remapped target patterns
        cues = rng.standard_normal((vocab_size, dim)).astype(np.float32)
        cues /= np.linalg.norm(cues, axis=-1, keepdims=True) + 1e-6
        targets_phase1 = np.tanh(rng.standard_normal((vocab_size, dim)).astype(np.float32))
        targets_phase2 = np.tanh(rng.standard_normal((vocab_size, dim)).astype(np.float32))
        schedule = [int(rng.integers(0, vocab_size)) for _ in range(steps)]
        midpoint = steps // 2

        for mode in UFWM_MODES:
            spec = UFWMSpecV1(
                enabled=True,
                mode=mode,
                num_heads=4,
                key_dim=16,
                value_dim=16,
                mlp_hidden_dim=32,
                lr=0.22,
                mlp_lr=0.10,
                momentum=0.75,
                erase_scale=0.18,
                gain=0.1,
                max_gain=0.2,
                ramp_steps=4,
                seed=seed,
            )
            engine = UniversalFastWeightEngine(input_dim=dim, output_dim=dim, spec=spec)
            seen_in_phase: set[int] = set()
            recall_losses: list[float] = []
            remap_losses: list[float] = []

            for t, idx in enumerate(schedule):
                if t == midpoint:
                    seen_in_phase.clear()
                cue_t = torch.from_numpy(cues[idx])
                tgt_t = torch.from_numpy(targets_phase1[idx] if t < midpoint else targets_phase2[idx])
                surp = 0.9 if (t >= midpoint and idx not in seen_in_phase) else 0.2

                # Measure pre-update recall loss on already-seen items in the current phase
                if idx in seen_in_phase:
                    p = engine._pool_input(cue_t)
                    ctx = engine._align_context(None)
                    joint = torch.cat([p, ctx], dim=0)
                    v_s = engine._pool_input(tgt_t)
                    q_h = torch.nn.functional.normalize(engine.query_proj(p).reshape(spec.num_heads, spec.key_dim), p=2, dim=-1)
                    k_raw = torch.nn.functional.normalize(engine.key_proj(p).reshape(spec.num_heads, spec.key_dim), p=2, dim=-1)
                    q_eff = torch.nn.functional.normalize(0.85 * k_raw + 0.15 * q_h, p=2, dim=-1)
                    v_h = torch.tanh(engine.val_proj(v_s)).reshape(spec.num_heads, spec.value_dim)
                    v_merged = engine.head_merge(v_h.reshape(spec.num_heads * spec.value_dim))
                    lin_rec = engine.head_merge(
                        torch.bmm(engine.fast_M, q_eff.unsqueeze(-1)).squeeze(-1).reshape(spec.num_heads * spec.value_dim)
                    )
                    q_m = torch.nn.functional.normalize(engine.mlp_key_proj(p), p=2, dim=-1)
                    h1, _ = engine._silu_and_grad(engine.mlp_w1 @ q_m + engine.mlp_b1)
                    mlp_rec = engine.mlp_w2 @ h1
                    if mode == 'titans_mlp':
                        comb = mlp_rec
                    elif mode == 'hybrid_universal':
                        w_mlp = float(torch.nn.functional.softmax(engine.hybrid_router(joint), dim=-1)[1].item())
                        comb = lin_rec + w_mlp * mlp_rec
                    else:
                        comb = lin_rec
                    pre_err = float(((comb - v_merged) ** 2).mean().item())
                    recall_losses.append(pre_err)
                    if t >= midpoint:
                        remap_losses.append(pre_err)

                # Now commit online test-time update
                engine.step(
                    cue_t,
                    target_signal=tgt_t,
                    surprisal=surp,
                    dopamine=0.85,
                    acetylcholine=0.80,
                    advance=True,
                    adapt=True,
                )
                seen_in_phase.add(idx)

            per_seed_losses[mode].append(float(np.mean(recall_losses)) if recall_losses else 0.0)
            per_seed_remap_losses[mode].append(float(np.mean(remap_losses)) if remap_losses else 0.0)

    for mode in UFWM_MODES:
        vals = np.asarray(per_seed_losses[mode], dtype=np.float64)
        rvals = np.asarray(per_seed_remap_losses[mode], dtype=np.float64)
        arms_out[mode] = {
            'mean_recall_mse': round(float(vals.mean()), 6),
            'std_recall_mse': round(float(vals.std()), 6),
            'mean_remap_mse': round(float(rvals.mean()), 6),
            'per_seed_recall_mse': [round(float(x), 6) for x in vals],
        }

    wy_check = verify_chunk_wy_equivalence(chunk_len=20, key_dim=16, value_dim=16, seed=seed_tuple[0])
    payload = {
        'schema': UFWM_BENCHMARK_SCHEMA,
        'schema_version': 1,
        'evidence_tier': 'controlled_synthetic_associative_benchmark',
        'seeds': list(seed_tuple),
        'steps': int(steps),
        'vocab_size': int(vocab_size),
        'arms': arms_out,
        'chunk_wy_equivalence': wy_check,
        'hybrid_beats_scrambled': bool(
            arms_out['hybrid_universal']['mean_recall_mse'] < arms_out['scrambled_control']['mean_recall_mse']
        ),
        'gdn2_beats_linear_hebbian_on_remap': bool(
            arms_out['miras_gdn2']['mean_remap_mse'] < arms_out['linear_hebbian']['mean_remap_mse']
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    payload['digest'] = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return payload
