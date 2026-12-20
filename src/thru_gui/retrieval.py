"""Off-axis hologram -> wrapped phase (stages 1-2 of the processing pipeline).

The +1 order is located once per sequence and reused, so carrier removal is
identical for every frame. The same peak and mask are stored with recordings
so the offline worker reproduces the live retrieval exactly.

Boundary handling (default since 2026-11-15): no spatial window; the
mean-subtracted hologram is zero-padded by `pad_px` on each side, demodulated
by the integer-bin carrier and low-pass filtered with the same circular mask,
then cropped (as in qpretrieve: mean subtraction + zero padding). A window that
tapers to zero (the former Tukey default, or PyQPI's full cosine) drives the
field amplitude to ~0 at the frame edge, so the wrapped phase there is noise:
on the plants_20x holograms 80-90 % of all residues sat within 8 px of the edge.
Zero padding stops the circular FFT from mixing opposite edges. Sessions
recorded earlier store window="tukey" and no pad_px, and reproduce unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import numpy as np

WINDOWS = ("none", "tukey", "hann")


def _window1d(n: int, kind: str, alpha: float = 0.1) -> np.ndarray:
    if kind == "none":
        return np.ones(n)
    if kind == "hann":
        return np.hanning(n)
    if kind == "tukey":  # flat centre, cosine taper over alpha/2 at each edge
        w = np.ones(n)
        edge = max(1, int(alpha * (n - 1) / 2))
        ramp = 0.5 * (1 - np.cos(np.pi * np.arange(edge) / edge))
        w[:edge], w[-edge:] = ramp, ramp[::-1]
        return w
    raise ValueError(f"window must be one of {WINDOWS}")


@dataclass
class RetrievalParams:
    window: str = "none"
    pad_px: int = 64                      # zero padding per side; 0 = circular FFT
    mask_radius_px: float | None = None   # None: |carrier| / 3; in FFT pixels of the longer side
    dc_radius_frac: float = 0.06          # DC exclusion radius, cycles per pixel
    mask_metric: str = "frequency"        # "frequency": DC disc and mask round in spatial frequency;
                                          # "fft_px": round in FFT pixels (sessions before 2026-11-19)
    invert: bool = False                  # take the -1 order instead (flips sign)
    # Filled in on the first frame of a sequence and then reused.
    peak: tuple[int, int] | None = None
    radius: float | None = None
    shape: tuple[int, int] | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RetrievalParams":
        d = dict(d)
        d.setdefault("pad_px", 0)         # sessions before pad_px used no padding
        d.setdefault("mask_metric", "fft_px")  # sessions before 2026-11-19: mask round in FFT pixels
        for k in ("peak", "shape"):
            if d.get(k) is not None:
                d[k] = tuple(int(v) for v in d[k])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def to_gray(frame: np.ndarray) -> np.ndarray:
    a = np.asarray(frame)
    if a.ndim == 3:  # colour video: use the mean of the channels
        a = a.mean(axis=2)
    return a.astype(np.float32, copy=False)


class OffAxisRetrieval:
    """Stateful retrieval: locate the +1 order on the first frame, then reuse."""

    def __init__(self, params: RetrievalParams | None = None):
        self.params = params or RetrievalParams()
        self._win = None
        self._mask = None
        self._ref_conj = None

    # -- setup -------------------------------------------------------------
    def reset(self):
        self.params.peak = self.params.radius = self.params.shape = None
        self._win = self._mask = None

    def _setup(self, holo: np.ndarray):
        H, W = holo.shape
        p = self.params
        self._win = np.outer(_window1d(H, p.window), _window1d(W, p.window)).astype(np.float32)
        # The peak search always sees a tapered spectrum (edge cross suppressed).
        det = "tukey" if p.window == "none" else p.window
        self._det_win = np.outer(_window1d(H, det), _window1d(W, det)).astype(np.float32)
        # Distances in the spectrum are measured in FFT pixels of the longer side (L), so that the
        # DC exclusion and the order mask are round in spatial frequency also on non-square frames
        # (one FFT pixel is 1/W cycles per pixel across but 1/H down).
        if p.mask_metric == "fft_px":     # legacy: reproduces sessions recorded before this change
            L, ky, kx, dc_r = None, 1.0, 1.0, p.dc_radius_frac * min(H, W)
        else:
            L = max(H, W)
            ky, kx, dc_r = L / H, L / W, p.dc_radius_frac * L
        if p.peak is None or p.shape != (H, W):
            spec = np.abs(np.fft.fftshift(np.fft.fft2((holo - holo.mean()) * self._det_win)))
            cy, cx = H // 2, W // 2
            yy, xx = np.ogrid[:H, :W]
            spec[((yy - cy) * ky) ** 2 + ((xx - cx) * kx) ** 2 < dc_r ** 2] = 0
            # Keep one half-plane: the two orders are mirror images through DC.
            half = (xx > cx) if not p.invert else (xx < cx)
            spec = spec * half
            py, px = np.unravel_index(int(np.argmax(spec)), spec.shape)
            carrier = float(np.hypot((py - cy) * ky, (px - cx) * kx))
            p.peak = (int(py), int(px))
            p.radius = float(p.mask_radius_px) if p.mask_radius_px else carrier / 3.0
            p.shape = (H, W)
        py, px = p.peak
        yy, xx = np.ogrid[:H, :W]
        self._mask = (((yy - py) * ky) ** 2 + ((xx - px) * kx) ** 2 <= p.radius ** 2)
        P = int(p.pad_px or 0)
        if P > 0:
            # Padded path: demodulate by the same integer-bin carrier, low-pass at DC.
            Hp, Wp = H + 2 * P, W + 2 * P
            fy, fx = (py - H // 2) / H, (px - W // 2) / W      # cycles per pixel
            ys, xs = np.arange(Hp) - P, np.arange(Wp) - P       # origin = pixel (0, 0)
            self._ramp_y = np.exp(-2j * np.pi * fy * ys)[:, None]
            self._ramp_x = np.exp(-2j * np.pi * fx * xs)[None, :]
            sh, sw = (H, W) if L is None else (L, L)
            d2 = (np.fft.fftfreq(Hp)[:, None] * sh) ** 2 + (np.fft.fftfreq(Wp)[None, :] * sw) ** 2
            self._pmask = d2 <= p.radius ** 2

    def spectrum(self, frame: np.ndarray) -> np.ndarray:
        """Log-magnitude spectrum, for display and figures."""
        holo = to_gray(frame)
        if self._win is None or self.params.shape != holo.shape:
            self._setup(holo)
        return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((holo - holo.mean()) * self._det_win))))

    # -- per frame -----------------------------------------------------------
    def field(self, frame: np.ndarray) -> np.ndarray:
        holo = to_gray(frame)
        if self._win is None or self.params.shape != holo.shape:
            self._setup(holo)
        H, W = holo.shape
        P = int(self.params.pad_px or 0)
        if P > 0:
            g = np.zeros((H + 2 * P, W + 2 * P), np.complex128)
            g[P:P + H, P:P + W] = (holo - holo.mean()) * self._win
            g *= self._ramp_y
            g *= self._ramp_x
            u = np.fft.ifft2(np.fft.fft2(g) * self._pmask)
            return u[P:P + H, P:P + W]
        F = np.fft.fftshift(np.fft.fft2((holo - holo.mean()) * self._win))
        py, px = self.params.peak
        F = np.roll(F * self._mask, (H // 2 - py, W // 2 - px), axis=(0, 1))
        return np.fft.ifft2(np.fft.ifftshift(F))

    def set_reference(self, frame: np.ndarray | None):
        """Stage 2: store conj(U0) of a sample-free hologram (None clears it)."""
        if frame is None:
            self._ref_conj = None
            return
        u0 = self.field(frame)
        self._ref_conj = np.conj(u0) / np.maximum(np.abs(u0), 1e-12)

    @property
    def has_reference(self) -> bool:
        return self._ref_conj is not None

    def wrapped_phase(self, frame: np.ndarray) -> np.ndarray:
        u = self.field(frame)
        if self._ref_conj is not None and self._ref_conj.shape == u.shape:
            u = u * self._ref_conj
        return np.angle(u)

    # -- GPU path (same arithmetic, CuPy) -----------------------------------
    def wrapped_phase_gpu(self, frame: np.ndarray, precision: str = "float64") -> np.ndarray:
        """Retrieval on the GPU; returns a host float64 array like wrapped_phase.

        The +1 order is still located on the CPU (first frame only). float32
        uses complex64 FFTs; float64 uses complex128.
        """
        import cupy as cp
        holo = to_gray(frame)
        if self._win is None or self.params.shape != holo.shape:
            self._setup(holo)
        key = (holo.shape, precision, self.params.peak, self.params.radius, self.params.pad_px,
               None if self._ref_conj is None else id(self._ref_conj))
        if getattr(self, "_gpu_key", None) != key:
            rdt = cp.float32 if precision == "float32" else cp.float64
            self._g_win = cp.asarray(self._win, dtype=rdt)
            self._g_mask = cp.asarray(self._mask)
            cdt = cp.complex64 if precision == "float32" else cp.complex128
            if int(self.params.pad_px or 0) > 0:
                self._g_ry = cp.asarray(self._ramp_y, dtype=cdt)
                self._g_rx = cp.asarray(self._ramp_x, dtype=cdt)
                self._g_pmask = cp.asarray(self._pmask)
            self._g_cdt = cdt
            self._g_ref = None if self._ref_conj is None else cp.asarray(
                self._ref_conj, dtype=cp.complex64 if precision == "float32" else cp.complex128)
            self._g_rdt = rdt
            self._gpu_key = key
        H, W = holo.shape
        g = cp.asarray(np.asarray(frame)).astype(self._g_rdt)
        if g.ndim == 3:
            g = g.mean(axis=2)
        P = int(self.params.pad_px or 0)
        if P > 0:
            gp = cp.zeros((H + 2 * P, W + 2 * P), self._g_cdt)
            gp[P:P + H, P:P + W] = (g - g.mean()) * self._g_win
            gp *= self._g_ry
            gp *= self._g_rx
            u = cp.fft.ifft2(cp.fft.fft2(gp) * self._g_pmask)[P:P + H, P:P + W]
        else:
            F = cp.fft.fftshift(cp.fft.fft2((g - g.mean()) * self._g_win))
            py, px = self.params.peak
            F = cp.roll(F * self._g_mask, (H // 2 - py, W // 2 - px), axis=(0, 1))
            u = cp.fft.ifft2(cp.fft.ifftshift(F))
        if self._g_ref is not None:
            u = u * self._g_ref
        return cp.asnumpy(cp.angle(u)).astype(np.float64)
