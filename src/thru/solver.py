import time
import numpy as np
from .numerics import wrap

def thru(w, *, tie_backend="cpu", tie_precision="float64"):
    from .tie import tie_unwrap
    from .projection import project_to_measurement
    from .routing import difficulty_diagnostics
    from .quality import tie_quality_map,integer_align
    mask=np.ones(w.shape,dtype=bool)
    started=time.perf_counter();raw=tie_unwrap(w,backend=tie_backend,precision=tie_precision);tie_time=time.perf_counter()-started
    aligned,projected,_,offset=project_to_measurement(raw,w,mask)
    diagnostics,_,residue_pixels=difficulty_diagnostics(w,aligned,projected,mask)
    extras={"tie_raw":raw,"projected":projected}
    if diagnostics["is_difficult"]:
        from .residual import run_snaphu
        q,qstats=tie_quality_map(w,aligned,mask,residue_pixels)
        residual=wrap(w-aligned)
        delta,_,runtime_ms=run_snaphu(residual,q,mask)
        final=integer_align(projected,(aligned+delta).astype(np.float32),mask)
        diagnostics.update(qstats);diagnostics.update(route="difficult",snaphu_runtime_s=runtime_ms/1000)
    else:final=projected;diagnostics.update(route="simple",snaphu_runtime_s=0.)
    diagnostics.update(tie_runtime_s=tie_time,circular_offset_rad=offset)
    if tie_backend != "cpu":
        diagnostics.update(tie_backend=tie_backend,tie_precision=tie_precision)
    return final,diagnostics,extras
