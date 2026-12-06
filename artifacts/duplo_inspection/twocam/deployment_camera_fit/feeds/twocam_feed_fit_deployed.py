#!/usr/bin/env python3
"""Direct native->BOX64x48 residual and resize probe (single decoder thread)."""
import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def qs(a):
    return dict(zip(("p05", "p50", "p95"), np.quantile(a, [.05,.5,.95]).tolist()))


def main(root):
    out=Path(__file__).resolve().parent
    episodes=[]
    for p in sorted((root/"meta/episodes").rglob("*.parquet")):
        episodes+=pq.read_table(p).to_pylist()
    results=[]
    for cam in ("side","top","wrist"):
        for ep in (0,16):
            e=episodes[ep]; k=f"videos/observation.images.{cam}"
            path=root/"videos"/f"observation.images.{cam}"/f"chunk-{e[k+'/chunk_index']:03d}"/f"file-{e[k+'/file_index']:03d}.mp4"
            c=av.open(str(path));s=c.streams.video[0];s.thread_type="NONE";s.codec_context.thread_count=1
            begin=e[k+"/from_timestamp"];c.seek(max(0,int(begin*1e6)-1000000))
            residual=[];resize_error=[];binomial_error=[];last=None;n=0
            roi=(slice(3,12),slice(11,21)) if cam=="side" else (slice(19,28),slice(2,9))
            for f in c.decode(video=0):
                if float(f.time)+1e-6<begin:continue
                native=f.to_ndarray(format="rgb24")
                box=np.asarray(Image.fromarray(native).resize((64,48),Image.Resampling.BOX)).astype(float)
                ffarea=f.reformat(width=64,height=48,format="rgb24",interpolation="AREA").to_ndarray().astype(float)
                resize_error.append(float(np.mean(np.abs(box-ffarea))))
                # Compare old deployed binomial smoothing with the recorded image itself.
                p=np.pad(box,((1,1),(1,1),(0,0)),mode="edge")
                filt=sum(p[y:y+48,x:x+64]*a*b for y,a in enumerate((1,2,1)) for x,b in enumerate((1,2,1)))/16
                binomial_error.append(float(np.mean(np.abs(filt-box))))
                if cam!="wrist" and last is not None:
                    d=(box-last)[roi]
                    # RMS upper-bounds per-frame noise: scene/illumination and codec both contribute.
                    d=d-d.mean((0,1),keepdims=True)
                    residual.append(float(np.sqrt(np.mean(d*d)/2)))
                last=box;n+=1
                if n>=24:break
            c.close()
            results.append({"camera":cam,"episode":ep,"frames":n,"units":"8-bit code values",
                            "fixed_patch_temporal_noise_upper_bound_sigma":qs(residual) if residual else None,
                            "PIL_BOX_vs_ffmpeg_AREA_MAE":qs(resize_error),
                            "old_binomial_vs_recorded_MAE":qs(binomial_error)})
    (out/"deployed_measurements.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
