"""Zero-LayerNorm Cayley-Elsasser loop block and fair controlled baselines."""

from .baselines import B1_Conv, B1_Looped
from .plasma_elsasser import ElsasserPlasmaLoopModel, dirac_chirality_swap_u, quat_left_boris_double
from .protocol import (
    EdgeBiasEncoder,
    InputEncoder,
    LoopModel,
    LoopOutput,
    RotaryEmbedding,
    audit_zero_ln,
    count_core_params,
    count_total_params,
)

__all__ = [
    "B1_Conv", "B1_Looped", "ElsasserPlasmaLoopModel",
    "dirac_chirality_swap_u", "quat_left_boris_double",
    "EdgeBiasEncoder", "InputEncoder", "LoopModel", "LoopOutput",
    "RotaryEmbedding", "audit_zero_ln", "count_core_params", "count_total_params",
]
