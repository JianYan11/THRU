"""Display online previews from the included real cells or a directory of NPZ frames.

This is a replay/integration example, not a camera driver. Each NPZ must contain
one wrapped 2-D array in radians. Titles show algorithm latency separately from
GUI throughput. Offline SNAPHU never runs in this display loop.
"""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import matplotlib.pyplot as plt
from thru import online_unwrap


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=Path,default=Path(__file__).resolve().parent/'data')
    p.add_argument('--backend',choices=['cpu','cupy'],default='cpu')
    p.add_argument('--precision',choices=['float64','float32'],default='float64')
    args=p.parse_args()
    paths=sorted(args.frames.glob('*.npz'))
    if not paths:p.error('No NPZ frames found')
    # Preload only for this tiny replay. A camera adapter should yield one frame at a time.
    frames=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as f:frames.append((path.name,f['wrapped']))
    fig,axs=plt.subplots(1,2,figsize=(10,5),layout='constrained')
    w=frames[0][1];images=[axs[0].imshow(w,cmap='twilight',vmin=-np.pi,vmax=np.pi),
                         axs[1].imshow(np.zeros_like(w),cmap='viridis')]
    for ax in axs:ax.set_xticks([]);ax.set_yticks([])
    for ax,im in zip(axs,images):fig.colorbar(im,ax=ax,label='rad')
    plt.show(block=False); i=0
    while plt.fignum_exists(fig.number):
        start=perf_counter();name,w=frames[i%len(frames)]
        result=online_unwrap(w,backend=args.backend,precision=args.precision)
        images[0].set_data(w);images[1].set_data(result.phase)
        images[1].set_clim(float(result.phase.min()),float(result.phase.max()))
        axs[0].set_title(name+' (replay)');axs[1].set_title('Online preview; unreviewed')
        fig.suptitle(f'TIE + projection: {result.elapsed_s*1000:.1f} ms | {args.backend} / {args.precision}')
        fig.canvas.draw_idle();plt.pause(.001)
        print(f'{name}: compute={result.elapsed_s*1000:.2f} ms, GUI loop={1000*(perf_counter()-start):.2f} ms',flush=True)
        i+=1


if __name__=='__main__':main()
