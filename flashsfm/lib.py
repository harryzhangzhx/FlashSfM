"""ctypes binding to the GPU library. Tensors are passed as raw device pointers."""

import ctypes, os, torch

_BACKEND = os.environ.get("FLASHSFM_BACKEND", "cuda").strip().lower()
if _BACKEND not in ("cuda", "hip"):
    raise ValueError(f"Unsupported FLASHSFM_BACKEND={_BACKEND!r}; expected 'cuda' or 'hip'")
_LIB = os.environ.get("FLASHSFM_LIB") or os.path.join(
    os.path.dirname(__file__), "libflashsfm_hip.so" if _BACKEND == "hip" else "libflashsfm.so"
)
_L = ctypes.CDLL(_LIB)


def _c(a):
    if isinstance(a, torch.Tensor):
        assert a.is_contiguous(), "raw pointers need contiguous tensors"
        return ctypes.c_void_p(a.data_ptr())
    if isinstance(a, bool) or isinstance(a, int):
        return ctypes.c_int(a)
    if isinstance(a, float):
        return ctypes.c_float(a)
    return a


def call(name, *a, ret=None):
    f = getattr(_L, name)
    f.restype = ret
    return f(*[_c(x) for x in a])
