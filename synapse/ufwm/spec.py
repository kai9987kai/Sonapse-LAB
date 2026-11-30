"""Versioned specification for Universal Fast-Weight Memory (UFWM v2).

Grounded in:
- Titans & MIRAS Framework (Behrouz, Zhong & Mirrokni, NeurIPS 2025): surprise-driven
  test-time gradient memorization with surprise momentum and adaptive retention.
- Gated DeltaNet-2 (2025-2026): decoupled channel-wise key-erase and value-write gates
  with chunkwise parallel WY representation.
- Test-Time Training MLP (Sun et al., 2024-2025): nonlinear two-layer fast-weight subnetwork
  adapted via closed-form analytical test-time gradients.

Contract:
- ``SynapseConfig().ufwm`` defaults to ``None`` and is omitted from ``to_dict()`` when ``None``
  so legacy configurations and checkpoint digests remain byte-for-byte unchanged.
- All modules use isolated local RNGs (never mutating global PyTorch/NumPy RNGs).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property
import hashlib
import json
import math
from typing import Any, Mapping

UFWM_SPEC_SCHEMA = 'UFWMSpecV1'
UFWM_SPEC_VERSION = 1
UFWM_MODES: tuple[str, ...] = (
    'hybrid_universal',
    'miras_gdn2',
    'titans_mlp',
    'coupled_delta',
    'linear_hebbian',
    'scrambled_control',
)


def _check_int(name: str, value: Any, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an int in [{low}, {high}]')
    return value


def _check_float(name: str, value: Any, low: float, high: float, *, low_open: bool = False, high_open: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    v = float(value)
    ok = math.isfinite(v) and (v > low if low_open else v >= low) and (v < high if high_open else v <= high)
    if not ok:
        raise ValueError(f'{name} out of range [{low}, {high}]')
    return v


@dataclass(frozen=True)
class UFWMSpecV1:
    """Immutable validated specification for Universal Fast-Weight Memory v2."""

    enabled: bool = False
    observe_only: bool = False
    mode: str = 'hybrid_universal'
    num_heads: int = 4
    key_dim: int = 16
    value_dim: int = 16
    mlp_hidden_dim: int = 32
    context_dim: int = 54
    lr: float = 0.08
    mlp_lr: float = 0.04
    momentum: float = 0.85
    erase_scale: float = 0.12
    write_scale: float = 1.0
    weight_bound: float = 2.5
    gain: float = 0.03
    max_gain: float = 0.25
    ramp_steps: int = 16
    neuromod_coupled: bool = True
    seed: int = 7

    def __post_init__(self) -> None:
        for bname in ('enabled', 'observe_only', 'neuromod_coupled'):
            if type(getattr(self, bname)) is not bool:
                raise ValueError(f'{bname} must be a boolean')
        if self.mode not in UFWM_MODES:
            raise ValueError(f'mode must be one of {UFWM_MODES}')
        _check_int('num_heads', self.num_heads, 1, 16)
        _check_int('key_dim', self.key_dim, 4, 256)
        _check_int('value_dim', self.value_dim, 4, 256)
        _check_int('mlp_hidden_dim', self.mlp_hidden_dim, 4, 512)
        _check_int('context_dim', self.context_dim, 0, 512)
        _check_int('ramp_steps', self.ramp_steps, 0, 4096)
        _check_int('seed', self.seed, 0, 2**31 - 1)
        _check_float('lr', self.lr, 0.0, 2.0)
        _check_float('mlp_lr', self.mlp_lr, 0.0, 2.0)
        _check_float('momentum', self.momentum, 0.0, 1.0, high_open=True)
        _check_float('erase_scale', self.erase_scale, 0.0, 1.0)
        _check_float('write_scale', self.write_scale, 0.0, 4.0)
        _check_float('weight_bound', self.weight_bound, 0.1, 100.0)
        _check_float('gain', self.gain, 0.0, 1.0)
        _check_float('max_gain', self.max_gain, 0.0, 2.0)
        if self.gain > self.max_gain:
            raise ValueError('gain cannot exceed max_gain')

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['schema'] = UFWM_SPEC_SCHEMA
        d['schema_version'] = UFWM_SPEC_VERSION
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'UFWMSpecV1':
        if not isinstance(data, Mapping):
            raise ValueError('UFWM spec must be a mapping')
        payload = dict(data)
        if payload.pop('schema', UFWM_SPEC_SCHEMA) != UFWM_SPEC_SCHEMA:
            raise ValueError('unsupported UFWM spec schema')
        if payload.pop('schema_version', UFWM_SPEC_VERSION) != UFWM_SPEC_VERSION:
            raise ValueError('unsupported UFWM spec schema_version')
        extra = set(payload) - set(cls.__dataclass_fields__)
        if extra:
            raise ValueError(f'unknown UFWM spec fields: {sorted(extra)}')
        return cls(**payload)

    @cached_property
    def spec_digest(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(canonical.encode('utf-8')).hexdigest()

    @classmethod
    def max_preset(cls, seed: int = 7) -> 'UFWMSpecV1':
        return cls(
            enabled=True,
            observe_only=False,
            mode='hybrid_universal',
            num_heads=4,
            key_dim=16,
            value_dim=16,
            mlp_hidden_dim=32,
            lr=0.08,
            mlp_lr=0.04,
            momentum=0.85,
            erase_scale=0.12,
            write_scale=1.0,
            gain=0.025,
            max_gain=0.15,
            ramp_steps=16,
            neuromod_coupled=True,
            seed=seed,
        )
