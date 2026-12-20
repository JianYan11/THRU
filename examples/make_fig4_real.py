"""Fig. 4 from a real hologram frame saved by frontend_benchmark.py.

    python examples/make_fig4_real.py results/.../bench/fig4_frame0.npz fig4_pipeline_real.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle


def main(npz, out):
    z = np.load(npz)
    holo, spec, psi = z["hologram"], z["spectrum"], z["psi"]
    phi, corr = z["phi_P"], z["corrected"]
    py, px = (int(v) for v in z["peak"])
    R = float(z["radius"])
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8})
    fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.05), gridspec_kw={"wspace": 0.08})

    def show(ax, img, cmap, title, label=None, vmin=None, vmax=None, ticks=None, ticklabels=None):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=8, pad=3)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
        if label is None:
            cb.ax.set_visible(False)
        else:
            cb.set_label(label, fontsize=7, labelpad=1)
            cb.ax.tick_params(labelsize=6, length=2, pad=1)
            if ticks is not None:
                cb.set_ticks(ticks, labels=ticklabels)
        return im

    # (a) zoom on a cell so the fringes are visible
    from scipy.ndimage import uniform_filter
    sm = uniform_filter(corr, 25)
    b = 80
    inner = sm[b:-b, b:-b]
    cy, cx = np.unravel_index(np.argmax(inner), inner.shape)
    cy, cx = cy + b, cx + b
    h = 40
    y0, x0 = max(cy - h, 0), max(cx - h, 0)
    show(axs[0], holo[y0:y0 + 2 * h, x0:x0 + 2 * h], "gray", "(a) Hologram\n(input, 80×80 zoom)")
    show(axs[1], spec, "magma", "(b) Stage 1: spectrum,\n+1 order masked")
    axs[1].add_patch(Circle((px, py), R, fill=False, ec="cyan", lw=1))
    axs[1].annotate("+1", (px, py - R - 25), color="cyan", ha="center", fontsize=7)
    show(axs[2], psi, "twilight", "(c) Stage 1 output:\n" + r"wrapped $\psi$", "rad",
         -np.pi, np.pi, [-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    lo, hi = np.percentile(phi, [0.5, 99.8])
    show(axs[3], phi, "viridis", "(d) Stage 3: THRU\n" + r"live $\phi_P$", "rad", lo, hi)
    lo, hi = np.percentile(corr, [0.5, 99.8])
    show(axs[4], corr, "viridis", "(e) Stage 4:\nbackground removed", "rad", lo, hi)
    axs[4].add_patch(Rectangle((x0, y0), 2 * h, 2 * h, fill=False, ec="white", lw=0.8))
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.rsplit(".", 1)[0] + ".pdf", bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
