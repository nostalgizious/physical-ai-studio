#!/usr/bin/env python3
"""Summarize existing measurements without decoding the archive again."""
import json
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent


def qs(a):
    a=np.asarray(a,dtype=float)
    return dict(zip(("p05","p50","p95"), np.quantile(a,[.05,.5,.95],axis=0).tolist())) if a.size else {}


def summarize():
    records=json.loads((OUT/"frame_measurements.json").read_text())
    edges=json.loads((OUT/"edge_measurements.json").read_text())
    result={}
    for cam in ("side","top","wrist"):
        result[cam]={}
        train=[r for r in records if r["camera"]==cam and r["split"]=="train" and "static_patch_rgb" in r]
        baseline=np.median([r["static_patch_rgb"] for r in train],axis=0)
        for split in ("train","holdout"):
            rr=[r for r in records if r["camera"]==cam and r["split"]==split]
            transitions=[r for r in rr if "mad64" in r]
            active=[]; policy=[]; episode_patch=[]; per_episode=[]
            policy_phases={str(p):[] for p in (0.,.5,1.,1.5,2.)}
            for ep in sorted(set(r["episode"] for r in rr)):
                er=[r for r in rr if r["episode"]==ep]
                d=np.array([r.get("mad64",0) for r in er])
                repeat=np.array([r.get("native_exact_repeat",False) for r in er])
                # Symmetric five-frame motion neighborhood disambiguates stationary scenes.
                threshold=2 if cam=="wrist" else .5
                motion=np.array([d[max(1,i-2):min(len(d),i+3)].max(initial=0)>threshold for i in range(len(d))])
                active.extend(repeat[motion & (np.arange(len(d))>0)].tolist())
                for phase,target in policy_phases.items():
                    chosen=np.round(np.arange(int((len(er)-1)/2.4)+1)*2.4+float(phase)).astype(int)
                    chosen=chosen[chosen<len(er)]
                    pol=[]
                    for a,b in zip(chosen[:-1],chosen[1:]):
                        if motion[a:b+1].any():
                            pol.append(bool(repeat[a+1:b+1].all()))
                    target.extend(pol)
                    if float(phase)==0:policy.extend(pol)
                p=np.median([r["static_patch_rgb"] for r in er if "static_patch_rgb" in r],axis=0)
                episode_patch.append(p/baseline)
                per_episode.append({"episode":ep,"frames":len(er),"exact_repeats":int(repeat.sum()),
                                    "motion_frames":int(motion[1:].sum()),"repeat_fraction":float(repeat[1:].mean()),
                                    "motion_repeat_fraction":float(repeat[motion & (np.arange(len(d))>0)].mean()) if motion[1:].any() else None,
                                    "patch_rgb_median":p.tolist(),"patch_gain_vs_train_median":(p/baseline).tolist()})
            sigmas=[v for er in edges if er["camera"]==cam and er["split"]==split for v in er["sigma_native_px"]]
            result[cam][split]={"frames":len(rr),"transitions":len(transitions),"exact_repeat_fraction":float(np.mean([r["native_exact_repeat"] for r in transitions])),
                               "motion_frames":len(active),"motion_exact_repeat_fraction":float(np.mean(active)),
                               "motion_policy12_5hz_steps":len(policy),"motion_policy_exact_stale_fraction":float(np.mean(policy)),
                               "motion_policy_stale_by_phase_frames":{p:float(np.mean(v)) for p,v in policy_phases.items()},
                               "near_repeat_mad64_lt_005_fraction":float(np.mean([r["mad64"]<.05 for r in transitions])),
                               "edge_sigma_native_px":qs(sigmas),"edge_sigma_deployed_x_px":qs(np.array(sigmas)/30),
                               "edge_sigma_deployed_y_px":qs(np.array(sigmas)/22.5),"accepted_edge_fits":len(sigmas),
                               "episode_patch_gain_vs_train_median":qs(episode_patch),
                               "neutral_rgb_content_summary_ONLY":qs([r["neutral_rgb"] for r in rr]),
                               "episode_details":per_episode}
            if cam=="wrist":
                value=result[cam][split].pop("episode_patch_gain_vs_train_median")
                result[cam][split]["moving_patch_content_ratio_NOT_sensor_gain"]=value
                for item in per_episode:
                    item["moving_patch_content_ratio_NOT_sensor_gain"]=item.pop("patch_gain_vs_train_median")
    (OUT/"analysis.json").write_text(json.dumps(result,indent=2))
    lines=["RECORDED RGB FEED AUDIT", "",
           "Archive: cad4bf20-4cae-440b-bf9c-4e9f39db9d5c; 20 episodes; 2493 frames per camera.",
           "Fit split: episodes 0..15 (2063 frames/camera); holdout 16..19 (430 frames/camera).",
           "All cameras: 1920x1080 RGB encoded as AV1 yuv420p, 30 fps, no audio; 7479 decoded frames, 7419 within-episode transitions.",
           "No metric depth exists in the archive. None was inferred or fitted from RGB.", "",
           "PROJECTION AND RESIZE",
           "No genuine letterbox observed. Native and deployed specimens and contact.jpg show image content reaching all edges.",
           "Native 16:9 full frame is area-stretched to 4:3 at 64x48; no crop.",
           "Pixel mapping: u64=(u1920+0.5)/30-0.5; v48=(v1080+0.5)/22.5-0.5.",
           "Thus fx64=fx1920/30, fy48=fy1080/22.5; map principal points by the same pixel-center rule.",
           "Use supersampled ray rendering and BOX area integration. Either a true 16:9 intermediate or an anisotropic-intrinsics 256x192 raster integrated 4x4 is valid.",
           "Direct 64x48 center-sampled rendering matches geometry if fx/fy are correct, but does not model pixel integration.",
           "Native RGB->PIL BOX and YUV->ffmpeg AREA differ by 1.2..2.0 code MAE; keep the deployment color/resize path fixed.","",
           "ACCEPTED HIGH-CONTRAST CLEAN EDGE SPREADS (Gaussian sigma native pixels)",
           "Camera split        p05     p50     p95     accepted fits"]
    for cam in result:
        for split,r in result[cam].items():
            q=r["edge_sigma_native_px"]
            lines.append(f"{cam:6} {split:7}  {q['p05']:7.3f} {q['p50']:7.3f} {q['p95']:7.3f}  {r['accepted_edge_fits']:5d}")
    lines += ["", "Edge method: 180 sampled native frames (start, 45%, 80% of each episode/camera), up to 45 clean straight edges/frame; median of nine tangent profiles; error-function fit; contrast>=35 codes; RMSE<=3 codes and <=3.5% contrast; reject textured endpoints, mixed/curved edges, sigma>8px.",
              "These are observable edge spreads, not a separately identified optical PSF: scene depth, motion, compression, and selection for clean edges contribute. This bounds the needed output softness without fitting scene objects into a camera kernel.",
              "Wrist median sigma is 0.089x0.119 output pixels (train), 0.086x0.115 held out; held-out p95 sigma_y 0.189.",
              "Old 3x3 [1,2,1] outer-product kernel has output sigma 0.707px. It is about 6x the observed wrist median sigma_y; applied to recorded BOX images it changes them by ~3.44 code MAE.",
              "Recommended nominal: update to area-supersampled rendering with no fixed post-64x48 blur. Optional native-equivalent wrist sigma ~2.6px may be applied before integration; do not add another 0.707px afterward.","",
              "CADENCE DURING MOTION (encoded presentation clock is 30Hz)",
              "Camera split      exact repeats at 30Hz    exact stale images at 12.5Hz, five phases"]
    for cam in result:
        for split,r in result[cam].items():
            v=list(r["motion_policy_stale_by_phase_frames"].values())
            lines.append(f"{cam:6} {split:7}    {r['motion_exact_repeat_fraction']*100:6.2f}%                  {min(v)*100:.2f}..{max(v)*100:.2f}%")
    lines += ["Motion is determined from the five-frame local neighborhood: RGB MAD64 >.5 codes fixed views, >2 codes wrist; exact repeats compare full native decoded luma hashes. Resting scenes cannot identify repeated sensor captures.",
              "12.5Hz policy indices are rounded k*30/12.5+phase; phases 0, .5, 1, 1.5, 2 native frames. A stale observation requires all native transitions since the previous observation to be exact repeats. This reports image freshness, not camera latency.",
              "No regular 15Hz pattern; repeats are irregular. Nominal wrist policy hold probability 0; at most ~1.5% occasional RGB hold may be retained as an explicit robustness prior. Do not transfer RGB cadence to absent depth streams.","",
              "PHOTOMETRY AND IDENTIFIABILITY",
              "Fixed side patch: 480x270 area RGB rows 15:70, cols 80:160 (static cardboard). Top patch: rows 105:160, cols 15:65 (table/reference-board edge). Temporal noise probe uses corresponding stationary patches in direct nativeRGB->BOX64x48, first 24 frames of episodes 0 and16.",
              "Per-episode median patch brightness, divided by training-median brightness: side train per-channel p05..p95 .964..1.022, holdout .989..1.014; top train .978..1.008, holdout .982...999.",
              "These ratios combine illumination and camera response. For this recording's lighting, relative gain jitter .95..1.05 covers them with margin. Old .75..1.25 gain is an uncertainty/robustness prior, not measured variation.",
              "Wrist viewpoint moves. Its patch brightness ratios and neutral-pixel summaries change with scene content and are NOT sensor-gain estimates. Do not fit wrist exposure, offset, gamma, per-channel mixing, or color response from full-frame scene statistics.",
              "No color chart, raw capture, exposure/white-balance metadata, or flat fields exist. Absolute photometric response, optical shading, sensor shot noise, and black level are not identifiable here. The old recorded_camera.py color matrix/640x480 blur belong to another capture and are not transferred.",
              "At direct BOX 64x48, fixed-patch temporal residual sigma upper-bound p95 is .59.. .68 8-bit codes (normalized .0023.. .0027); it includes codec and changing illumination after removal of patch-mean change. Compression may suppress raw sensor noise, so this is a decoded-feed quantity.",
              "Recommended nominal Gaussian output noise sigma .002 (~.51 code), supported by fixed-view decoded feeds. Wrist sensor noise is not independently identified; apply as a nominal proxy and retain .012 (~3.06 codes) only as an explicit robustness prior. Do not claim an archive fit for bias +/- .05.","",
              "FILES AND REPRODUCTION",
              "twocam_feed_fit.py:full-frame cadence/hash and native-edge measurements; frame_measurements.json,edge_measurements.json,summary.json,contact.jpg,native/deployed specimen pairs.",
              "twocam_feed_fit_deployed.py:direct nativeRGB->BOX64x48 residual/resize probe; deployed_measurements.json.",
              "twocam_feed_fit_analyze.py:analysis.json and this report, no decode required.",
              "Run from workspace root with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --with av --with pyarrow --with pillow --with scipy python <script> <extracted-archive-root>. Analyzer only needs numpy and no root argument.",
              "Decoder thread count is1. Full audit took about10 CPU minutes. Runtime modules were not modified."]
    (OUT/"report.txt").write_text("\n".join(lines)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":summarize()
