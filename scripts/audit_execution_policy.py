#!/usr/bin/env python3
"""Replay saved selection and measured fingers without connecting to hardware.

Uses recorded detector outputs and camera poses, and today's measured tool.
Historical outcomes are evidence labels, not validation of counterfactual moves.
Run with the foundgrasp environment from the repository root.
"""
import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from efg.config import load_config
from efg.execution_geometry import ExecutionScene
from efg.floor import load_floor_surface
from efg.paths import import_grasp_group
from efg.postprocess import open_width_m
from efg.selection import SelectedGrasp, select_grasp
from efg.transforms import grasp_to_base, tool_pose_from_grasp, offset_along_tool_z, lifted


def cases(root):
    for path in sorted(root.glob('*/delivery_events.jsonl')):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event.get('type') != 'trial_result':
                continue
            meta = event.get('metadata', {})
            if not meta.get('input_prefix'):
                continue
            yield path.parent / meta['input_prefix'], event
    # This later trial had no scale and was recorded by the runner instead.
    trial = root / 'trim_trial_20261201_184315'
    run = trial / 'artifacts/20261201_184709_foundgrasp'
    if run.exists():
        check = json.loads((run / 'cycle001_attempt00_execution_geometry.json').read_text())['selected']
        row = np.load(run / 'cycle001_attempt00_grasps.npy', allow_pickle=False)[check['index']]
        yield run / 'cycle001_attempt00', dict(control_outcome='success',
            operator_observation='Failed grasp: closed above object; controller completion is not grasp success',
            delivery_detected=None, reason='scale_disabled', metadata=dict(cycle=1, method='foundgrasp',
                grasp_camera=row.tolist(), T_base_tcp_grasp=check['T_base_tcp_grasp']))


def candidate(g, transform, cfg, insertion):
    rotation, point = grasp_to_base(transform, g)
    pose = tool_pose_from_grasp(rotation, point, insertion_m=insertion)
    return SelectedGrasp(0, float(g.score), float(g.width), open_width_m(g.width, cfg), 1,
                         pose, offset_along_tool_z(pose, cfg['selection']['pre_grasp_offset_m']),
                         lifted(pose, cfg['selection']['lift_height_m']), point,
                         reference_insertion_m=float(g.depth))


def replay(prefix, event, cfg):
    meta = event.get('metadata', {})
    cfg = copy.deepcopy(cfg)
    cfg['detector']['name'] = meta.get('method', 'foundgrasp')
    with np.load(str(prefix) + '_frame.npz', allow_pickle=False) as archive:
        frame = {key: archive[key] for key in ('depth_m', 'K', 'T_base_cam')}
    group = import_grasp_group()(np.load(str(prefix) + '_grasps.npy', allow_pickle=False))
    scene = ExecutionScene.from_frame(frame['depth_m'], frame['K'], frame['T_base_cam'], cfg)
    floor = load_floor_surface(cfg['floor_limit']) if cfg['floor_limit']['enabled'] else None
    result = dict(input=str(prefix.relative_to(ROOT)), candidates=len(group),
                  control_outcome=event.get('control_outcome'),
                  control_reason=event.get('control_reason'),
                  delivery_detected=event.get('delivery_detected'),
                  operator_observation=event.get('operator_observation'), variants={})
    if 'grasp_camera' in meta:
        g = import_grasp_group()(np.array(meta['grasp_camera'])[None])[0]
        result['recorded_selected_stages'] = {}
        for label, extra in (('predicted_depth', 0.), ('extra_50mm', .05)):
            s = candidate(g, frame['T_base_cam'], cfg, float(g.depth) + extra)
            result['recorded_selected_stages'][label] = scene.inspect(s)
        s = candidate(g, frame['T_base_cam'], cfg, float(g.depth))
        s.T_tcp_grasp = np.asarray(meta['T_base_tcp_grasp'])
        s.T_tcp_pre = offset_along_tool_z(s.T_tcp_grasp, cfg['selection']['pre_grasp_offset_m'])
        result['recorded_selected_stages']['recorded_tcp_current_tool'] = scene.inspect(s)
    for name, extra, policy, clearance in (
        ('configured_extra50_reject3', .05, 'reject', .003),
        ('predicted_depth_reject3', 0., 'reject', .003),
        ('extra50_trim_preserve_depth3', .05, 'trim', .003),
        ('predicted_depth_reject1_SENSITIVITY_ONLY', 0., 'reject', .001),
    ):
        cfg['selection']['approach_extra_m'] = extra
        cfg['selection']['use_grasp_depth'] = True
        scene.policy, scene.clearance = policy, clearance
        report = select_grasp(group, frame['T_base_cam'], cfg, robot=None,
                              floor_map=floor, geometry_prepare=scene.prepare)
        s = report.selected
        result['variants'][name] = dict(selected=None if s is None else dict(
            index=s.index, reference_insertion_m=s.reference_insertion_m,
            executed_insertion_m=float((s.T_tcp_grasp[:3, 3]-s.p_base) @ s.T_tcp_grasp[:3, 2]),
            target=s.T_tcp_grasp.tolist(), check=s.execution_geometry), rejected=report.rejected)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    report = dict(tool=cfg['gripper'], floor=cfg['floor_limit'], sources={}, cases=[], errors=[],
                  limits=['Historical scenes replayed with current measured tool, floor and geometry constraints.',
                          'Detector outputs are saved outputs; no retraining or new inference.',
                          'No IK or native controller preflight. Surviving selection does not mean executable or successful.',
                          'Observed surfaces only; occlusion, camera/housing/arm, closing and carried-object collisions unmodelled.',
                          '1 mm clearance is sensitivity analysis only, not an approved setting.',
                          'No camera/robot/gripper/scale connection. No active settings changed.'])
    for name in ('efg/execution_geometry.py', 'efg/selection.py', 'efg/floor.py', 'configs/base.yaml'):
        report['sources'][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    for index, (prefix, event) in enumerate(cases(args.outputs.resolve()), 1):
        try:
            report['cases'].append(replay(prefix, event, cfg))
        except Exception as exc:
            report['errors'].append(dict(input=str(prefix), error=f'{type(exc).__name__}: {exc}'))
        if index % 10 == 0:
            print(f'Processed {index}, errors {len(report["errors"])}', flush=True)
    summary = dict(cases=len(report['cases']), errors=len(report['errors']),
                   control_outcomes=dict(Counter(c['control_outcome'] for c in report['cases'])),
                   variants={})
    for name in report['cases'][0]['variants'] if report['cases'] else ():
        summary['variants'][name] = dict(
            scenes_with_candidate=sum(c['variants'][name]['selected'] is not None for c in report['cases']),
            by_recorded_control_outcome={key: dict(total=sum(c['control_outcome']==key for c in report['cases']),
                scenes_with_candidate=sum(c['control_outcome']==key and c['variants'][name]['selected'] is not None
                                          for c in report['cases'])) for key in summary['control_outcomes']})
    report['summary'] = summary
    (args.out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if report['errors']:
        raise SystemExit('Some scenes could not be replayed; see report errors, not silently counted as rejections')


if __name__ == '__main__':
    main()
