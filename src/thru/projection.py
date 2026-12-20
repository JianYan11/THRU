import numpy as np
PI = np.pi
TWOPI = 2.0 * np.pi

def circular_offset(unwrapped: np.ndarray, wrapped: np.ndarray, mask: np.ndarray) -> float:
    """Estimate the arbitrary global phase constant modulo 2*pi."""
    diff = unwrapped[mask] - wrapped[mask]
    return float(np.angle(np.mean(np.exp(1j * diff))))

def project_to_measurement(unwrapped: np.ndarray, wrapped: np.ndarray, mask: np.ndarray):
    offset = circular_offset(unwrapped, wrapped, mask)
    aligned = unwrapped.astype(np.float64) - offset
    wrap_count = np.zeros_like(aligned, dtype=np.int32)
    wrap_count[mask] = np.rint((aligned[mask] - wrapped[mask]) / TWOPI).astype(np.int32)
    projected = np.full_like(aligned, np.nan, dtype=np.float64)
    projected[mask] = wrapped[mask] + TWOPI * wrap_count[mask]
    return aligned.astype(np.float32), projected.astype(np.float32), wrap_count, offset

def robust_align_to(reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return candidate - np.median(candidate[mask] - reference[mask])

def jump_metrics(unwrapped: np.ndarray, mask: np.ndarray) -> tuple[int, float]:
    dx = np.diff(unwrapped, axis=1)
    dy = np.diff(unwrapped, axis=0)
    mx = mask[:, 1:] & mask[:, :-1]
    my = mask[1:, :] & mask[:-1, :]
    count = int(((np.abs(dx) > PI) & mx).sum() + ((np.abs(dy) > PI) & my).sum())
    total = int(mx.sum() + my.sum())
    return count, count / total if total else float("nan")

def jump_map(phase: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = np.zeros_like(mask, dtype=bool)
    dx = (np.abs(np.diff(phase, axis=1)) > PI) & mask[:, 1:] & mask[:, :-1]
    dy = (np.abs(np.diff(phase, axis=0)) > PI) & mask[1:, :] & mask[:-1, :]
    result[:, 1:] |= dx
    result[:, :-1] |= dx
    result[1:, :] |= dy
    result[:-1, :] |= dy
    return result
