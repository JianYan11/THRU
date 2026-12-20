import numpy as np
from scipy.ndimage import binary_dilation
from .numerics import wrap_to_pi
TWOPI = 2.0 * np.pi

def phase_residues(wrapped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = wrap_to_pi(np.diff(wrapped, axis=1))
    gy = wrap_to_pi(np.diff(wrapped, axis=0))
    loop = gx[:-1, :] + gy[:, 1:] - gx[1:, :] - gy[:, :-1]
    charge = np.rint(loop / TWOPI).astype(np.int8)
    residue_pixels = np.zeros_like(wrapped, dtype=bool)
    residue_pixels[:-1, :-1] = charge != 0
    return charge, residue_pixels

def tie_quality_map(
    wrapped: np.ndarray,
    tie_aligned: np.ndarray,
    mask: np.ndarray,
    residue_pixels: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build a phase-only confidence proxy for SNAPHU, not a physical coherence map."""
    residual = np.abs(wrap_to_pi(tie_aligned - wrapped))
    tie_confidence = np.cos(0.5 * residual) ** 2

    gx = wrap_to_pi(np.diff(wrapped, axis=1))
    gy = wrap_to_pi(np.diff(wrapped, axis=0))
    curvature = np.zeros_like(wrapped, dtype=np.float64)
    curvature[:, 1:-1] += np.abs(wrap_to_pi(gx[:, 1:] - gx[:, :-1]))
    curvature[1:-1, :] += np.abs(wrap_to_pi(gy[1:, :] - gy[:-1, :]))
    scale = max(float(np.percentile(curvature[mask], 90)), 1e-6)
    local_confidence = np.exp(-curvature / scale)

    quality = np.sqrt(tie_confidence * local_confidence)
    quality = 0.05 + 0.94 * quality
    unreliable_near_residue = binary_dilation(residue_pixels, iterations=3)
    quality[unreliable_near_residue] = np.minimum(quality[unreliable_near_residue], 0.08)
    quality[~mask] = 0.0
    quality = quality.astype(np.float32)
    stats = {
        "quality_min": float(quality[mask].min()),
        "quality_median": float(np.median(quality[mask])),
        "quality_p95": float(np.percentile(quality[mask], 95)),
        "quality_max": float(quality[mask].max()),
        "quality_below_0_2_ratio": float(np.mean(quality[mask] < 0.2)),
    }
    return quality, stats

def integer_align(reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> np.ndarray:
    cycles = np.rint(np.median((candidate[mask] - reference[mask]) / TWOPI))
    return candidate - TWOPI * cycles

def continuous_align(reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return candidate - np.median(candidate[mask] - reference[mask])

def connected_component_stats(conncomp: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    values, counts = np.unique(conncomp[mask], return_counts=True)
    positive = counts[values > 0]
    return {
        "snaphu_component_count": int(np.sum(values > 0)),
        "snaphu_unassigned_ratio": float(np.mean(conncomp[mask] == 0)),
        "snaphu_largest_component_ratio": (
            float(positive.max() / mask.sum()) if positive.size else 0.0
        ),
    }
