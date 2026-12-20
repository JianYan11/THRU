import time
import numpy as np
import snaphu

def run_snaphu(
    wrapped_input: np.ndarray,
    corr: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    igram = np.exp(1j * wrapped_input).astype(np.complex64)
    start = time.perf_counter()
    unwrapped, conncomp = snaphu.unwrap(
        igram,
        corr,
        nlooks=20.0,
        cost="smooth",
        init="mcf",
        mask=mask.astype(np.uint8),
        ntiles=(1, 1),
    )
    runtime_ms = (time.perf_counter() - start) * 1000.0
    return np.asarray(unwrapped, dtype=np.float32), np.asarray(conncomp), runtime_ms
