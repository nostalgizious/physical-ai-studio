"""Reproduce camera measurements; truth is used only by this evaluation harness."""
from pathlib import Path
import json
import os
import time
import numpy as np
from plate_scene import sample_layout
from plate_vision import PlateCameras, augment

SCENE = Path('artifacts/duplo_inspection/plate/scene.xml')
REFERENCES = Path('artifacts/duplo_inspection/multiview/references.npz')
OUTPUT = SCENE.parent / 'vision_audit.json'
JOINTS = np.array([.10940166, -.92905451, .94979010, .83579908, 1.71876634, .56])

def summary(rows):
    errors = [row['xy_error_m'] for row in rows if row['observed']]
    return {'trials': len(rows), 'acquired': sum(row['observed'] for row in rows),
            'correct_color': sum(row['correct_color'] for row in rows),
            'within_15mm_xy': sum(row['observed'] and row['xy_error_m'] < .015 for row in rows),
            'median_xy_mm': float(np.median(errors) * 1000) if errors else None,
            'p95_xy_mm': float(np.quantile(errors, .95) * 1000) if errors else None}

report = {'camera_inputs': ['two metric depth images', 'two registered visible RGB images', 'wrist RGB'],
          'student_other_inputs': ['measured robot encoders', 'initial hover XY from robot FK'],
          'target_color_mode': 'automatic pixel inference',
          'evaluation_truth': 'only this harness uses poses/colors to render and score; feature extraction receives pixels/calibration/encoders',
          'feature_dim': 352, 'layout_seed_range': [1000, 1071], 'layouts': [], 'tracking': {}}
selected_slots = tuple(map(int, os.environ.get('PAI_VISION_AUDIT_TRACK_SLOTS', '0,3,4,5').split(',')))
if selected_slots != (0,3,4,5) and OUTPUT.exists():
    report['tracking'] = json.loads(OUTPUT.read_text()).get('tracking', {})
started = time.perf_counter()
with PlateCameras(SCENE) as cameras:
    render_seconds, feature_seconds = [], []
    object_errors, object_counts = [], []
    for index in range(72):
        slot = index % 6
        layout = sample_layout(np.array([.235, 0, .0096, 1, 0, 0, 0]), 1000 + index, target_slot=slot)
        before = time.perf_counter()
        packet = cameras.capture(np.r_[JOINTS, layout.poses.ravel()], layout.colors)
        render_seconds.append(time.perf_counter() - before)
        for profile in ('clean', 'reflection', 'severe'):
            extractor = cameras.make_extractor()
            altered = augment(packet, profile, seed=index + 10)
            before = time.perf_counter()
            features = extractor.features(altered, None, extractor.cue_from_joints(JOINTS), JOINTS)
            feature_seconds.append(time.perf_counter() - before)
            error = None if extractor.target is None else float(np.linalg.norm(extractor.target.xyz[:2] - layout.poses[0,:2]))
            report['layouts'].append({'seed': 1000 + index, 'target_slot': slot, 'target_color': layout.colors[0],
                                      'profile': profile, 'observed': extractor.target is not None,
                                      'correct_color': extractor.color == layout.colors[0], 'xy_error_m': error,
                                      'ambiguous': extractor.ambiguous})
            if profile == 'clean':
                object_counts.append(len(extractor.last_detections))
                for pose, color in zip(layout.poses, layout.colors):
                    distances = [np.linalg.norm(item.xyz[:2] - pose[:2]) for item in extractor.last_detections if item.color == color]
                    object_errors.append(min(distances, default=1.0))
    report['profiles'] = {profile: summary([row for row in report['layouts'] if row['profile'] == profile])
                          for profile in ('clean', 'reflection', 'severe')}
    report['obstacles'] = {'objects': len(object_errors), 'within_15mm_xy': int(np.sum(np.asarray(object_errors) < .015)),
                           'median_xy_mm': float(np.median(object_errors) * 1000),
                           'p95_xy_mm': float(np.quantile(object_errors,.95) * 1000),
                           'six_candidates_layouts': object_counts.count(6), 'layouts': len(object_counts)}
    report['latency'] = {'capture_median_ms': float(np.median(render_seconds)*1000),
                         'features_median_ms': float(np.median(feature_seconds)*1000)}
    OUTPUT.write_text(json.dumps(report,indent=2,default=lambda value:value.item())+"\n")
    print("initial layouts",report["profiles"],flush=True)
    with np.load(REFERENCES, allow_pickle=False) as bank:
        sequence = bank['qpos'][15, :int(bank['lengths'][15]):4].copy()
    for slot in selected_slots:
        layout = sample_layout(sequence[0,6:13], 2001, target_slot=slot)
        profiles = ('clean','reflection','severe') if slot in (0,3) else ('clean',)
        extractors = {profile: cameras.make_extractor() for profile in profiles}
        cue = extractors['clean'].cue_from_joints(sequence[0,:6])
        rows = {profile: [] for profile in profiles}
        for index, pose in enumerate(sequence):
            packet = cameras.capture(np.r_[pose,layout.poses[1:].ravel()], layout.colors)
            for profile, extractor in extractors.items():
                values = extractor.features(augment(packet, profile, seed=901, step=index), None, cue, pose[:6])
                target_error = 1.0 if extractor.target is None else float(np.linalg.norm(extractor.target.xyz-pose[6:9]))
                other_error = 1.0 if extractor.target is None else min(
                    [np.linalg.norm(extractor.target.xyz-other[:3]) for other,color in zip(layout.poses[1:],layout.colors[1:])
                     if color==layout.colors[0]], default=1.0)
                rows[profile].append({'error': target_error, 'observed': bool(values[265]),
                                      'wrong_instance': target_error > other_error})
        for profile, records in rows.items():
            errors = np.array([row['error'] for row in records])
            report['tracking'][layout.colors[0]+'/'+profile] = {
                'reference_clip_index':15,'frames':len(records),'decision_stride':4,
                'observed':sum(row['observed'] for row in records),'within_30mm_3d':int(np.sum(errors<.030)),
                'median_3d_mm':float(np.median(errors)*1000),'p95_3d_mm':float(np.quantile(errors,.95)*1000),
                'wrong_nearest_same_color_instance_frames':sum(row['wrong_instance'] for row in records)}
        OUTPUT.write_text(json.dumps(report,indent=2,default=lambda value:value.item())+'\n')
        print('finished',layout.colors[0],report['tracking'][layout.colors[0]+'/clean'],flush=True)
report['elapsed_s']=time.perf_counter()-started
report['latest_run_tracking_slots']=list(selected_slots)
report['elapsed_s_scope']='This invocation, including initial 72-layout audit; earlier tracking entries are retained when selecting a subset.'
report['limitations']=['XYZ describes visible surfaces rather than a privileged object center.',
                       'Dense red occlusions can hide or merge nuisance detections; no hidden object positions are supplied.',
                       'Sensor startup loss/ambiguity produces no target; long dropout retains decaying stale observations.']
OUTPUT.write_text(json.dumps(report,indent=2,default=lambda value:value.item())+'\n')
print(json.dumps({key:report[key] for key in ('profiles','obstacles','latency','tracking','elapsed_s')},indent=2,default=lambda value:value.item()))
