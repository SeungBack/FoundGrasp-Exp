"""Compare saved grasp commands with today's geometry preparation, offline.

This audits the *recorded candidate and closing symmetry*, not a new selection.
No detector, IK, hardware connection or motion command is invoked. A delivered
object is evidence of delivery, not a collision-free label. Reported gripper
percentages are command values, not measured physical openings.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from efg.config import load_config
from efg.execution_geometry import ExecutionScene, commanded_gap
from efg.floor import clamp_to_floor, load_floor_surface
from efg.motion_command import PlanRejected
from efg.postprocess import open_width_m
from efg.se3 import inv_se3, pose_delta, xarm_pose_to_se3
from efg.selection import SelectedGrasp
from efg.transforms import grasp_to_base, lifted, offset_along_tool_z, tool_pose_from_grasp


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grasp_from_row(row):
    row = np.asarray(row, dtype=float)
    if row.shape != (17,) or not np.isfinite(row).all():
        raise ValueError('Recorded grasp must contain 17 finite values')
    return SimpleNamespace(score=row[0], width=row[1], depth=row[3],
                           rotation_matrix=row[4:13].reshape(3, 3), translation=row[13:16])


def recorded_symmetry(rotation, point, recorded_pose):
    poses = {sign: tool_pose_from_grasp(rotation, point, closing_sign=sign)
             for sign in (1, -1)}
    sign = min(poses, key=lambda s: np.linalg.norm(poses[s][:3, :3]-recorded_pose[:3, :3]))
    if not np.allclose(poses[sign][:3, :3], recorded_pose[:3, :3], atol=1e-6, rtol=0):
        raise ValueError('Recorded orientation is not either grasp closing symmetry')
    return sign


def candidate_from_record(meta, camera, cfg):
    g = grasp_from_row(meta['grasp_camera'])
    rotation, point = grasp_to_base(camera, g)
    recorded = np.asarray(meta['T_base_tcp_grasp'], dtype=float)
    sign = recorded_symmetry(rotation, point, recorded)
    sel = cfg['selection']
    reference = float(g.depth) if sel.get('use_grasp_depth', True) else 0.
    extra = float(sel.get('approach_extra_m', 0.))
    if not np.isfinite([reference, extra]).all() or min(reference, extra) < 0:
        raise ValueError('Invalid depth/extra insertion')
    pose = tool_pose_from_grasp(rotation, point, sign, reference+extra)
    return g, SelectedGrasp(
        0, float(g.score), float(g.width), open_width_m(g.width, cfg), sign,
        pose, offset_along_tool_z(pose, sel['pre_grasp_offset_m']),
        lifted(pose, sel['lift_height_m']), point, reference_insertion_m=reference)


def opening_percent(width, cfg):
    return commanded_gap(width, cfg)*1000/float(cfg['gripper']['stroke_mm'])*100


def flange_pose(tcp_pose, cfg):
    offset = np.array(cfg['robot']['tcp_offset_mm_deg'], dtype=float)
    offset[3:] = np.radians(offset[3:])
    return tcp_pose @ inv_se3(xarm_pose_to_se3(offset))


def compare_command(meta, candidate, recorded_cfg, current_cfg):
    recorded = np.asarray(meta['T_base_tcp_grasp'], dtype=float)
    current = candidate.T_tcp_grasp
    distance, angle = pose_delta(recorded, current)
    old_flange, new_flange = (flange_pose(recorded, recorded_cfg),
                             flange_pose(current, current_cfg))
    flange_distance, flange_angle = pose_delta(old_flange, new_flange)
    old_pct = opening_percent(meta['open_width_m'], recorded_cfg)
    new_pct = opening_percent(candidate.open_width_m, current_cfg)
    return dict(tcp_delta_mm=((current[:3, 3]-recorded[:3, 3])*1000).tolist(),
                tcp_distance_mm=distance*1000, tcp_angle_deg=angle,
                flange_delta_mm=((new_flange[:3, 3]-old_flange[:3, 3])*1000).tolist(),
                flange_distance_mm=flange_distance*1000, flange_angle_deg=flange_angle,
                recorded_open_percent=old_pct, current_open_percent=new_pct,
                tcp_equal=distance <= 1e-8 and angle <= 1e-4,
                flange_equal=flange_distance <= 1e-8 and flange_angle <= 1e-4,
                opening_command_equal=abs(old_pct-new_pct) <= 1e-8)


def prepare_recorded_candidate(meta, frame, cfg):
    """Replay production floor/scene order; do not replace a rejected candidate."""
    g, candidate = candidate_from_record(meta, frame['T_base_cam'], cfg)
    floor_cfg = cfg.get('floor_limit', {})
    floor = load_floor_surface(floor_cfg) if floor_cfg.get('enabled', False) else None
    ec = cfg.get('execution_collision', {})
    scene = (ExecutionScene.from_frame(frame['depth_m'], frame['K'], frame['T_base_cam'], cfg)
             if ec.get('enabled', False) else None)
    stages = []
    for _ in range(5):
        before = candidate.T_tcp_grasp.copy()
        if floor is not None:
            revised, back = clamp_to_floor(candidate, g, floor, cfg)
            stages.append(dict(stage='floor', accepted=revised is not None, backoff_m=float(back)))
            if revised is None:
                return candidate, stages, False
            candidate = revised
        if scene is not None:
            stages.append(dict(stage='scene', policy=scene.policy))
            try:
                inspection = scene.inspect(candidate)
                stages[-1]['inspection'] = inspection
                candidate = scene.prepare(candidate)
                stages[-1]['accepted'] = True
            except PlanRejected as exc:
                stages[-1].update(accepted=False, reason=str(exc))
                return candidate, stages, False
        if np.allclose(before, candidate.T_tcp_grasp, atol=1e-8, rtol=0):
            return candidate, stages, True
    stages.append(dict(stage='convergence', accepted=False))
    return candidate, stages, False


def review_run(folder, cfg):
    folder = Path(folder).resolve()
    manifest_path, events_path = folder/'manifest.json', folder/'delivery_events.jsonl'
    manifest = json.loads(manifest_path.read_text())
    old_cfg = manifest['config']
    if old_cfg['detector']['name'] != cfg['detector']['name']:
        raise ValueError('Use a configuration for the recorded detector; opening semantics differ')
    result = dict(run=str(folder), input_sha256={str(p): digest(p) for p in (manifest_path, events_path)},
                  recorded_calibration_sha256=manifest.get('calibration_sha256'), cases=[])
    for line_number, line in enumerate(events_path.read_text().splitlines(), 1):
        event = json.loads(line)
        if event['type'] != 'trial_result':
            continue
        meta = event['metadata']
        frame_path = folder/(Path(meta['input_prefix']).name+'_frame.npz')
        result['input_sha256'][str(frame_path)] = digest(frame_path)
        with np.load(frame_path, allow_pickle=False) as archive:
            frame = {k: archive[k] for k in ('T_base_cam', 'depth_m', 'K')}
        # Reconstruct using the historic configuration first. This is a check
        # against a recorded target, not proof of historical source equivalence.
        baseline, _, _ = prepare_recorded_candidate(meta, frame, old_cfg)
        baseline_comparison = compare_command(meta, baseline, old_cfg, old_cfg)
        if not baseline_comparison['tcp_equal'] or not baseline_comparison['opening_command_equal']:
            raise ValueError(f'Cannot reconstruct recorded command in trial {event["trial_id"]}')
        _, requested = candidate_from_record(meta, frame['T_base_cam'], cfg)
        prepared, stages, accepted = prepare_recorded_candidate(meta, frame, cfg)
        comparison = compare_command(meta, prepared, old_cfg, cfg)
        result['cases'].append(dict(
            trial=event['trial_id'], event_line=line_number,
            delivery_detected=event.get('delivery_detected'), control_outcome=event.get('control_outcome'),
            baseline_reconstruction=baseline_comparison,
            requested=compare_command(meta, requested, old_cfg, cfg),
            prepared_or_last_before_rejection=comparison, geometry_stages=stages,
            recorded_candidate_passes_geometry=accepted,
            command_equivalent=accepted and all(comparison[k] for k in
                ('tcp_equal', 'flange_equal', 'opening_command_equal'))))
    if not result['cases']:
        raise ValueError(f'No recorded trial results in {folder}')
    delivered = [c for c in result['cases'] if c['delivery_detected'] is True]
    result['summary'] = dict(
        trials=len(result['cases']), delivery_detected=len(delivered),
        delivered_tcp_equal=sum(c['prepared_or_last_before_rejection']['tcp_equal'] for c in delivered),
        delivered_flange_equal=sum(c['prepared_or_last_before_rejection']['flange_equal'] for c in delivered),
        delivered_opening_equal=sum(c['prepared_or_last_before_rejection']['opening_command_equal'] for c in delivered),
        delivered_geometry_rejected=sum(not c['recorded_candidate_passes_geometry'] for c in delivered),
        delivered_command_equivalent=sum(c['command_equivalent'] for c in delivered))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', action='append', required=True, type=Path)
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--detector', help='Original run CLI detector override; no inference is performed')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.detector is not None:
        cfg['detector']['name'] = args.detector
    sources = [Path(__file__), *(ROOT/p for p in (
        'efg/transforms.py', 'efg/postprocess.py', 'efg/selection.py', 'efg/floor.py',
        'efg/execution_geometry.py', 'efg/gripper.py', 'configs/base.yaml'))]
    hashes = {str(p.resolve()): digest(p) for p in sources}
    report = dict(scope='recorded_candidate_command_contract_without_hardware', config=cfg,
                  source_sha256=hashes, current_hand_eye_sha256=digest(cfg['calib']['hand_eye']),
                  limits=['No inference, pool selection, IK, controller preflight or hardware.',
                          'Frozen recorded camera pose; calibration is fingerprinted, not re-estimated.',
                          'Delivery detection is not a collision-free label or an object count.',
                          'Opening percentage and flange target differences are not measured physical errors.'],
                  runs=[review_run(p, cfg) for p in args.run_dir])
    if any(digest(p) != h for p, h in hashes.items()):
        raise RuntimeError('Source changed during replay; discard this comparison')
    # This command writes only its report, never configuration or baseline data.
    destination = args.output.resolve()
    if destination.suffix != '.json' or destination.exists():
        raise ValueError('Output must be a new JSON file; existing evidence is not overwritten')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    for run in report['runs']:
        print(Path(run['run']).name, json.dumps(run['summary'], ensure_ascii=False))
    print(f'Report: {destination}')


if __name__ == '__main__':
    main()
