import numpy as np

def tie_unwrap(wrapped: np.ndarray, *, backend="cpu", precision="float64") -> np.ndarray:
    """Unwrap on CPU (the historical default) or optional CuPy/CUDA.

    Both backends return a host float32 array. CPU computation remains float64;
    GPU float32 computation is an explicit, separately validated option.
    """
    if backend == "cupy":
        from .tie_cupy import tie_unwrap_cupy
        return tie_unwrap_cupy(wrapped, precision=precision)
    if backend != "cpu":
        raise ValueError("TIE backend must be 'cpu' or 'cupy'")
    if precision != "float64":
        raise ValueError("The reference CPU backend computes in float64")
    W = np.asarray(wrapped, dtype=np.float64)
    Ny, Nx = W.shape
    W2 = np.concatenate([W, np.fliplr(W)], axis=1)
    W2 = np.concatenate([W2, np.flipud(W2)], axis=0)
    fy = 0.5 / Ny * np.arange(-Ny, Ny)
    fx = 0.5 / Nx * np.arange(-Nx, Nx)
    fsqr = (np.tile(fx, (2 * Ny, 1)) ** 2 +
            np.tile(fy.reshape(-1, 1), (1, 2 * Nx)) ** 2)
    epos = np.exp(1j * W2)
    eneg = np.exp(-1j * W2)
    tmp = np.fft.ifft2(np.fft.ifftshift(fsqr * np.fft.fftshift(np.fft.fft2(epos))))
    g = np.imag(eneg * tmp)
    inv_fsqr = np.zeros_like(fsqr)
    inv_fsqr[fsqr > 0] = 1.0 / fsqr[fsqr > 0]
    rec = np.fft.ifft2(np.fft.ifftshift(inv_fsqr * np.fft.fftshift(np.fft.fft2(g))))
    return np.real(rec[:Ny, :Nx]).astype(np.float32)
