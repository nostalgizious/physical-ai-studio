#!/usr/bin/env python3
"""CPU-only, single-decoder-thread feed audit; no depth inference.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --with av --with pyarrow --with pillow --with scipy python <this script> <archive-root>.
Episodes 0..15 are the fitting split, 16..19 the untouched reporting split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.special import ndtr

CAMERAS = ("side", "top", "wrist")
OUT = Path(__file__).resolve().parent


def quantiles(v):
    a = np.asarray(v, dtype=float)
    return dict(zip(("p05", "p25", "p50", "p75", "p95"), np.quantile(a, [.05, .25, .5, .75, .95]).tolist())) if a.size else {}


def fit_edges(gray, max_edges=45):
    """Error-function edge spread fits, rejecting texture/curvature/mixed edges.

    Selected on native sharpness/contrast, NOT fitted sigma; report distribution
    because object boundaries and motion can only overestimate optical blur.
    """
    gray = gray.astype(float)
    smooth = ndimage.gaussian_filter(gray, 1)
    gy, gx = np.gradient(smooth)
    mag = np.hypot(gx, gy)
    local = mag == ndimage.maximum_filter(mag, size=31)
    local[:22] = local[-22:] = False
    local[:, :22] = local[:, -22:] = False
    y, x = np.where(local & (mag > 5))
    order = np.argsort(mag[y, x])[::-1][:max_edges * 4]
    profiles, sigmas, contrast, errors = [], [], [], []
    t = np.arange(-18, 18.01, .5)
    for j in order:
        yy, xx = y[j], x[j]
        nx, ny = gx[yy, xx] / mag[yy, xx], gy[yy, xx] / mag[yy, xx]
        # Average nine parallel profiles over a short tangent span.
        tangent = np.arange(-4, 5)[:, None]
        vals = ndimage.map_coordinates(gray, [yy + ny*t + nx*tangent, xx + nx*t - ny*tangent], order=1)
        p = np.median(vals, axis=0)
        lo, hi = np.mean(p[:8]), np.mean(p[-8:])
        if hi-lo < 35 or np.std(p[:8]) > 6 or np.std(p[-8:]) > 6:
            continue
        fit = least_squares(lambda z: z[0] + z[1]*ndtr((t-z[2])/z[3])-p,
                            [lo, hi-lo, 0, 2], bounds=([-10, 25, -5, .15], [265, 260, 5, 12]), max_nfev=50)
        rmse = np.sqrt(np.mean(fit.fun**2))
        # Clean straight edges should have one rise, flat ends, and low fit error.
        if rmse > 3.0 or rmse/(hi-lo) > .035 or np.quantile(np.std(vals, axis=0), .75) > 10:
            continue
        if fit.x[3] > 8:
            continue
        sigmas.append(float(fit.x[3])); contrast.append(float(fit.x[1])); errors.append(float(rmse))
        profiles.append(p.tolist())
        if len(sigmas) >= max_edges:
            break
    return {"sigma_native_px": sigmas, "contrast": contrast, "rmse": errors}


def main(root):
    episodes = []
    for p in sorted((root / "meta/episodes").rglob("*.parquet")):
        episodes.extend(pq.read_table(p).to_pylist())
    records, frames, edge_records, video_records = [], [], [], []
    for cam in CAMERAS:
        key = f"videos/observation.images.{cam}"
        for path in sorted((root / "videos" / f"observation.images.{cam}").rglob("*.mp4")):
            file_index = int(path.stem.split("-")[-1])
            these = [e for e in episodes if e[key+"/file_index"] == file_index]
            starts = {int(round(e[key+"/from_timestamp"]*30)): e for e in these}
            stops = {int(round(e[key+"/to_timestamp"]*30)): e for e in these}
            sample_at = {}
            for e in these:
                begin = int(round(e[key+"/from_timestamp"]*30))
                for frac in (0., .45, .8):
                    sample_at[begin+int((e["length"]-1)*frac)] = e["episode_index"]
            c = av.open(str(path)); s = c.streams.video[0]
            s.thread_type = "NONE"; s.codec_context.thread_count = 1
            video_records.append({"camera":cam,"file":file_index,"width":s.width,"height":s.height,
                                  "rate":str(s.average_rate),"codec":s.codec_context.name,"pixel_format":s.pix_fmt,
                                  "frames":s.frames})
            previous = previous_native_hash = None
            ep = None
            for i,f in enumerate(c.decode(video=0)):
                if i in starts:
                    ep = starts[i]["episode_index"]; previous = previous_native_hash = None
                small = f.reformat(width=480, height=270, format="rgb24", interpolation="AREA").to_ndarray()
                low = np.asarray(Image.fromarray(small).resize((64,48), Image.Resampling.BOX))
                # YUV luma hash identifies exact decoded repeats independent of color conversion.
                plane = f.planes[0]
                lum = np.frombuffer(plane, np.uint8).reshape(plane.height,plane.line_size)[:f.height,:f.width]
                digest = hashlib.blake2b(lum, digest_size=8).hexdigest()
                row = {"camera":cam,"episode":ep,"split":"train" if ep < 16 else "holdout", "file":file_index,
                       "frame":i,"time":float(f.time),"mean_rgb":small.mean((0,1)).tolist(),
                       "border_mean":np.r_[small[0].reshape(-1),small[-1].reshape(-1),small[:,0].reshape(-1),small[:,-1].reshape(-1)].mean().item(),
                       "dark_border_fraction":float(np.mean(np.all(small[[0,-1],:,:]<6,axis=-1))),
                       "neutral_rgb":np.median(small[(small.max(-1)-small.min(-1)<18)&(small.mean(-1)>80)&(small.mean(-1)<220)],axis=0).tolist()}
                if previous is not None:
                    d = np.abs(small.astype(float)-previous[0])
                    dl = low.astype(float)-previous[1]
                    row.update({"native_exact_repeat":digest==previous_native_hash,"mad480":float(d.mean()),
                                "changed2_fraction480":float(np.mean(d>2)),"mad64":float(np.abs(dl).mean()),
                                "rms64":float(np.sqrt(np.mean(dl**2)))})
                    # Static corner crops in top/side avoid arm and task objects.
                    if cam=="side": roi = (slice(15,70),slice(80,160))
                    elif cam=="top": roi = (slice(105,160),slice(15,65))
                    else: roi = (slice(20,70),slice(30,100))
                    patch = small[roi].astype(float)
                    row["static_patch_rgb"] = patch.mean((0,1)).tolist()
                    row["static_patch_temporal_rms"] = float(np.sqrt(np.mean((patch-previous[0][roi])**2)))
                previous = (small,low); previous_native_hash = digest
                records.append(row)
                if i in sample_at:
                    rgb = f.to_ndarray(format="rgb24")
                    gray = np.mean(rgb,axis=-1)
                    er = {"camera":cam,"episode":ep,"frame":i,"split":row["split"],**fit_edges(gray)}
                    edge_records.append(er)
                    frames.append((cam,ep,i,Image.fromarray(rgb).resize((320,180))))
                    # One native specimen per camera and split, no thousands of PNGs.
                    if ep in (0,16) and i in starts:
                        Image.fromarray(rgb).save(OUT/f"{cam}_ep{ep}_native.jpg",quality=94)
                        Image.fromarray(rgb).resize((64,48),Image.Resampling.BOX).resize((512,384),Image.Resampling.NEAREST).save(OUT/f"{cam}_ep{ep}_deployed.png")
            c.close()
            print(f"{cam} file{file_index}: {i+1} frames",flush=True)
    (OUT/"frame_measurements.json").write_text(json.dumps(records,separators=(",",":")))
    (OUT/"edge_measurements.json").write_text(json.dumps(edge_records,separators=(",",":")))
    summary = {"split":{"train":list(range(16)),"holdout":list(range(16,20))},"videos":video_records,"cameras":{}}
    for cam in CAMERAS:
        summary["cameras"][cam] = {}
        for split in ("train","holdout"):
            rr = [r for r in records if r["camera"]==cam and r["split"]==split]
            transitions = [r for r in rr if "mad480" in r]
            ee = [v for er in edge_records if er["camera"]==cam and er["split"]==split for v in er["sigma_native_px"]]
            # Exact and near repeat rates have different semantics; motion disambiguated later.
            summary["cameras"][cam][split] = {"frames":len(rr),"transitions":len(transitions),
               "exact_repeat_fraction":float(np.mean([r["native_exact_repeat"] for r in transitions])),
               "mad480":quantiles([r["mad480"] for r in transitions]),"mad64":quantiles([r["mad64"] for r in transitions]),
               "edge_sigma_native_px":quantiles(ee),"accepted_edges":len(ee),
               "static_patch_rgb":quantiles([r["static_patch_rgb"] for r in transitions]),
               "static_patch_temporal_rms":quantiles([r["static_patch_temporal_rms"] for r in transitions]),
               "dark_border_fraction":quantiles([r["dark_border_fraction"] for r in rr])}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    board=Image.new("RGB",(4*320,3*205)); draw=ImageDraw.Draw(board)
    for row,cam in enumerate(CAMERAS):
        for col,ep in enumerate((0,5,10,16)):
            chosen=next(f for f in frames if f[0]==cam and f[1]==ep)
            board.paste(chosen[3],(col*320,row*205+25));draw.text((col*320+6,row*205+5),f"{cam} episode {ep}",fill="white")
    board.save(OUT/"contact.jpg",quality=92)
    print(json.dumps(summary["cameras"],indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
