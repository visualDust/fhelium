from ..ir import IntegerAttr, IntegerType, register_attribute_builder
from ._fhelium_ckks_ops_gen import *  # noqa: F403
from .._mlir_libs._fhelium_compiler import *  # noqa: F403
from .._mlir_libs._fhelium_ckks_types import *  # noqa: F403


@register_attribute_builder("APIntAttr")
def _integer(value: int, context=None) -> IntegerAttr:
    # Signless, at least 64 bits wide and wide enough for the sign bit.
    width = max(64, -(-(int(value).bit_length() + 1) // 64) * 64)
    return IntegerAttr.get(
        IntegerType.get_signless(width, context=context), int(value)
    )
