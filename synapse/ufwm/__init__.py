"""Universal Fast-Weight Memory (UFWM v2) package."""
from .bridge import (
    UFWM_BENCHMARK_SCHEMA,
    UFWMBusChannel,
    run_ufwm_benchmark,
    verify_chunk_wy_equivalence,
)
from .core import (
    UFWM_STATE_SCHEMA,
    UniversalFastWeightEngine,
    chunk_wy_gated_delta,
    sequential_gated_delta_reference,
)
from .spec import UFWM_MODES, UFWM_SPEC_SCHEMA, UFWM_SPEC_VERSION, UFWMSpecV1

__all__ = [
    'UFWM_SPEC_SCHEMA',
    'UFWM_SPEC_VERSION',
    'UFWM_STATE_SCHEMA',
    'UFWM_BENCHMARK_SCHEMA',
    'UFWM_MODES',
    'UFWMSpecV1',
    'UniversalFastWeightEngine',
    'UFWMBusChannel',
    'chunk_wy_gated_delta',
    'sequential_gated_delta_reference',
    'verify_chunk_wy_equivalence',
    'run_ufwm_benchmark',
]
