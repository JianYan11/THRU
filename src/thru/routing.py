import numpy as np
from .quality import phase_residues
from .projection import jump_metrics
PI = np.pi
# Routing uses one indicator: the share of pixels that projection moved by more than pi/2.
# Threshold 2.5e-3: the largest value that let no wrong live frame through on the 1,800 simulated
# maps (2026-11-10). Residue density and jump density are still computed and logged, not used to route.
CORRECTION_OVER_PI_2_THRESHOLD = 2.5e-3

def difficulty_diagnostics(
    wrapped: np.ndarray,
    tie: np.ndarray,
    projected: np.ndarray,
    mask: np.ndarray,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    charge, residue_pixels = phase_residues(wrapped)
    correction = projected[mask] - tie[mask]
    jump_length, jump_density = jump_metrics(projected, mask)
    diagnostics: dict[str, object] = {
        "residue_count": int(np.count_nonzero(charge)),
        "residue_density": float(np.mean(charge != 0)),
        "projection_changed_over_pi_2_ratio": float(np.mean(np.abs(correction) > PI / 2)),
        "projected_large_jump_length": int(jump_length),
        "projected_jump_density": float(jump_density),
    }
    triggers = []
    if diagnostics["projection_changed_over_pi_2_ratio"] > CORRECTION_OVER_PI_2_THRESHOLD:
        triggers.append("projection_changed_over_pi_2_ratio")
    diagnostics["difficulty_triggers"] = ";".join(triggers)
    diagnostics["is_difficult"] = bool(triggers)
    return diagnostics, charge, residue_pixels
