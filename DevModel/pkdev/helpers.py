"""
Script with helper functions.
"""

from typing import Any, Optional
from torch.types import Tensor


__all__ = [
    'exists',
    'set_default',
    'extract',
    'execute_every',
]


def exists(value: Any) -> bool:
    """Checks input `value` existence."""
    return value is not None


def set_default(val: Any, default: Any) -> Any:
    """Sets default value for input `val` in case it doesn't exist."""
    return val if exists(val) else default


def extract(vals: Tensor, t: Tensor, x_dims: int) -> Tensor:
    """
    Extracts the appropriate `vals_t` value for a batch of indices, for
    a generic signal (e.g., images, latent vectors, video, etc.).
    """
    b, *_ = t.shape
    out = vals.gather(-1, t)
    return out.reshape(b, *((1,) * (x_dims - 1)))


def execute_every(epoch: int, step: Optional[int]) -> bool:
    """Returns boole flag for `epoch` reaching given `step`."""
    if exists(step):
        return epoch % step == 0
    return False


# end