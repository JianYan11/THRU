"""Original wrapping definitions, preserving their distinct expressions."""
import numpy as np
PI = np.pi
TWOPI = 2.0 * np.pi

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    return (x + PI) % TWOPI - PI
