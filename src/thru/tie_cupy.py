"""Optional NVIDIA GPU TIE backend; no CuPy import on the CPU path.

Mirror extension, DC treatment, FFT normalization and float32 output match
tie.py. Frequency arrays use FFT order, eliminating full-array fftshift copies.
Only two real frequency grids per (device, shape, precision) are cached, with
an LRU bound so varying image sizes do not retain unlimited device memory.
"""
from functools import lru_cache


def _cupy():
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError(
            "The cupy TIE backend requires CuPy and a compatible NVIDIA CUDA "
            "runtime; see README.md. CPU remains available."
        ) from exc
    return cp


@lru_cache(maxsize=4)
def _frequency_grids(device_id, ny, nx, precision):
    cp = _cupy()
    with cp.cuda.Device(device_id):
        dtype = cp.dtype(precision)
        fy = cp.fft.fftfreq(2 * ny).astype(dtype)
        fx = cp.fft.fftfreq(2 * nx).astype(dtype)
        spectrum = fy[:, None] ** 2 + fx[None, :] ** 2
        # Avoid dividing by zero, then explicitly set the arbitrary DC to zero.
        inverse = spectrum.copy()
        inverse[0, 0] = 1
        cp.reciprocal(inverse, out=inverse)
        inverse[0, 0] = 0
        return spectrum, inverse


def clear_grid_cache():
    """Release cached grid references; CuPy's memory/FFT pools are independent."""
    _frequency_grids.cache_clear()


def tie_unwrap_device(wrapped, *, precision="float64"):
    """Return a device float32 array; caller controls synchronization/transfer.

    Accept a host or device 2-D image, or a same-size batch (..., H, W).
    Batch transforms operate only on the final two spatial axes.
    """
    if precision not in ("float64", "float32"):
        raise ValueError("GPU precision must be 'float64' or 'float32'")
    cp = _cupy()
    w = cp.asarray(wrapped, dtype=precision)
    if w.ndim < 2 or min(w.shape[-2:]) == 0:
        raise ValueError("TIE expects nonempty spatial dimensions (..., H, W)")
    ny, nx = w.shape[-2:]
    spectrum, inverse = _frequency_grids(cp.cuda.Device().id, ny, nx, precision)
    mirrored = cp.concatenate((w, cp.flip(w, axis=-1)), axis=-1)
    mirrored = cp.concatenate((mirrored, cp.flip(mirrored, axis=-2)), axis=-2)
    epos = cp.exp(1j * mirrored)
    tmp = cp.fft.ifft2(spectrum * cp.fft.fft2(epos, axes=(-2, -1)), axes=(-2, -1))
    g = cp.imag(cp.conj(epos) * tmp)
    del tmp, mirrored, epos
    rec = cp.fft.ifft2(inverse * cp.fft.fft2(g, axes=(-2, -1)), axes=(-2, -1))
    return cp.real(rec[..., :ny, :nx]).astype(cp.float32)


def tie_unwrap_cupy(wrapped, *, precision="float64"):
    """Drop-in host-in/host-out TIE; transfer completion is included in timing."""
    cp = _cupy()
    if getattr(wrapped, "ndim", None) != 2:
        # Match the reference public interface: one 2-D image per THRU call.
        raise ValueError("TIE expects a 2-D image")
    return cp.asnumpy(tie_unwrap_device(wrapped, precision=precision))
