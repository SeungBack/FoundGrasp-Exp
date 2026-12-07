#!/usr/bin/env python3
"""Offline comparison of saved grasp checks and commanded finger volumes.

Reads saved RGB-D, camera poses, commands and manifests only; never imports a
robot driver. The measured geometry is a counterfactual on historical frames,
not proof of what tool/gap was physically present then. No live settings change.

Example:
  python scripts/audit_grasp_collision.py outputs/<run> --out outputs/<audit>
"""
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from efg.paths import FOUNDGRASP_ROOT, add_vendor_paths, import_grasp_group
from efg.postprocess import backproject, shared_filter, uses_standalone_foundgrasp


def fingers(points, gap, *, length=.080, breadth=.025, thickness=.007,
            sweep=0., inset=0.):
    """Points in the two fingers in TCP coordinates: z approach, y opening.

    The open gap is excluded. Sweep is a straight, fixed-orientation approach
    along +z, not the controller's blended path. Inset tests the volume's core
    separately; neither test is an external-force or physical-contact label.
    """
    x, y, z = np.asarray(points).T
    return ((np.abs(x) < breadth / 2 - inset)
            & (np.abs(y) > gap / 2 + inset)
            & (np.abs(y) < gap / 2 + thickness - inset)
            & (z > -length - sweep + inset) & (z < -inset))


def command_grasp(row, T_base_cam, T_base_tcp, gap):
    """Anchor a GraspNet row at the executed TCP; depth=0 makes it the tip.

    GraspNet (x,y,z) = TCP (z,y,-x). This also preserves the chosen jaw symmetry.
    """
    T = np.linalg.solve(T_base_cam, T_base_tcp)
    out = np.array(row, dtype=float, copy=True)
    out[1], out[3] = gap, 0.
    out[4:13] = np.column_stack((T[:3, 2], T[:3, 1], -T[:3, 0])).ravel()
    out[13:16] = T[:3, 3]
    return out


def tool_points(points_cam, T_base_cam, T_base_tcp):
    base = points_cam @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]
    return (base - T_base_tcp[:3, 3]) @ T_base_tcp[:3, :3]


def check_native(detector, row, cd, dimensions=None):
    # Copy the detector so a variant cannot alter the baseline geometry.
    variant = copy.copy(detector)
    row = row.copy()
    if dimensions is not None:
        variant.finger_length = dimensions['length']
        variant.finger_width = dimensions['thickness']
        row[2] = dimensions['breadth']
    result = variant.detect(import_grasp_group()(row[None]),
                            approach_dist=cd.get('approach_dist_m', .05),
                            collision_thresh=cd.get('thresh', .01), return_ious=True)
    return {'reject': bool(result[0][0]), 'occupancy_ratio': float(result[1][0][0]),
            'part_ratios': dict(zip(('left', 'right', 'palm', 'approach'),
                                   (float(v[0]) for v in result[1][1:])))}


def replay_execution(frame, saved, cfg, command, gap):
    """Run the production geometry/selection code on recorded data; no IK.

    This is a counterfactual with current dimensions/settings and the saved
    camera transform, not a physical collision label for an old experiment.
    """
    from efg.execution_geometry import ExecutionScene
    from efg.floor import load_floor_surface
    from efg.selection import SelectedGrasp, select_grasp
    from efg.transforms import offset_along_tool_z, lifted

    scene = ExecutionScene.from_frame(frame['depth_m'], frame['K'], frame['T_base_cam'], cfg)
    gr = SelectedGrasp(0, 0., gap, gap, 1, command,
                       offset_along_tool_z(command, cfg['selection']['pre_grasp_offset_m']),
                       lifted(command, cfg['selection']['lift_height_m']), command[:3, 3].copy())
    recorded = scene.inspect(gr)
    floor = load_floor_surface(cfg['floor_limit']) if cfg['floor_limit']['enabled'] else None
    gg = import_grasp_group()(saved)
    out = dict(recorded_command_observed_overlap=recorded, candidates=len(gg),
               ik_checked=False, policies={})
    for policy in ('reject', 'trim'):
        scene.policy = policy
        survivors, rejected = [], []
        for i in range(len(gg)):
            report = select_grasp(gg[i:i+1], frame['T_base_cam'], cfg, robot=None,
                                  floor_map=floor, geometry_prepare=scene.prepare)
            s = report.selected
            if s is None:
                rejected.append(dict(index=i, reasons=report.rejected))
            else:
                survivors.append(dict(index=i, score=s.score,
                    T_base_tcp_grasp=s.T_tcp_grasp.tolist(),
                    requested_insertion_mm=float((cfg['selection']['approach_extra_m']
                        + (gg[i].depth if cfg['selection']['use_grasp_depth'] else 0))*1000),
                    executed_insertion_mm=float((s.T_tcp_grasp[:3, 3]-s.p_base) @ s.T_tcp_grasp[:3, 2]*1000),
                    check=s.execution_geometry))
        out['policies'][policy] = dict(survivors=survivors, rejected=rejected)
    return out


def plot_case(path, frame, row, T_tcp, gap, dimensions, points, hit, title):
    """Scientific comparison plot; wireframes and points use the same saved K."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    K, T_cam = frame['K'], frame['T_base_cam']
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    axes[0].imshow(frame['rgb'])
    axes[0].set_title('Saved image + checked finger volumes')
    axes[1].set_title('Same scene in commanded TCP coordinates')
    Q = tool_points(points, T_cam, T_tcp)
    near = (np.abs(Q[:, 0]) < .05) & (np.abs(Q[:, 1]) < .1) & (np.abs(Q[:, 2]) < .13)
    axes[1].scatter(Q[near, 1] * 1000, Q[near, 2] * 1000, s=2, color='.72', rasterized=True)
    axes[1].scatter(Q[hit, 1] * 1000, Q[hit, 2] * 1000, s=5, color='#c53030', rasterized=True)
    R = row[4:13].reshape(3, 3)
    predicted = np.eye(4)
    predicted[:3, :3] = np.column_stack((-R[:, 2], R[:, 1], R[:, 0]))
    predicted[:3, 3] = row[13:16] + row[3] * R[:, 0]
    commanded = np.linalg.solve(T_cam, T_tcp)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i ^ j) in (1, 2, 4)]
    all_pixels = []
    for T, width, dims, color in (
            (predicted, row[1], dict(length=.06, breadth=row[2], thickness=.01), '#268bd2'),
            (commanded, gap, dimensions, '#f39c12')):
        for sign in (-1, 1):
            corners = np.array(list(itertools.product(
                [-dims['breadth']/2, dims['breadth']/2],
                [sign * width/2, sign * (width/2 + dims['thickness'])],
                [-dims['length'], 0.])))
            cam = corners @ T[:3, :3].T + T[:3, 3]
            uvh = cam @ K.T
            uv = uvh[:, :2] / uvh[:, 2:]
            all_pixels.append(uv)
            local = tool_points(cam, T_cam, T_tcp)
            for i, j in edges:
                axes[0].plot(uv[[i, j], 0], uv[[i, j], 1], color=color, lw=1.4)
                axes[1].plot(local[[i, j], 1]*1000, local[[i, j], 2]*1000, color=color, lw=1.4)
    uvh = points[hit] @ K.T
    uv = uvh[:, :2] / uvh[:, 2:]
    axes[0].scatter(uv[:, 0], uv[:, 1], s=3, color='#c53030', alpha=.6, rasterized=True)
    corners = np.concatenate(all_pixels)
    axes[0].set_xlim(max(0, corners[:, 0].min()-100), min(frame['rgb'].shape[1], corners[:, 0].max()+100))
    axes[0].set_ylim(min(frame['rgb'].shape[0], corners[:, 1].max()+100), max(0, corners[:, 1].min()-100))
    axes[0].set_axis_off()
    axes[1].set_xlabel('TCP y / opening direction (mm)')
    axes[1].set_ylabel('TCP z / approach direction (mm); tip = 0')
    axes[1].set_aspect('equal')
    axes[1].set_ylim(-130, 35)
    axes[1].grid(alpha=.2)
    axes[1].legend(handles=[Line2D([], [], color=c, label=t) for c, t in (
        ('#268bd2', 'Original nominal fingers at predicted depth'),
        ('#f39c12', 'Measured finger envelope at commanded pose'),
        ('#c53030', 'Scene points inside measured envelope'))], fontsize=8, loc='lower left')
    fig.suptitle(title + '\nGeometry overlap is not a verified physical collision', fontsize=12)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def audit_run(run, dimensions, geometry_cfg, output, *, execution_replay=False):
    add_vendor_paths(FOUNDGRASP_ROOT)
    from utils.collision_detector import ModelFreeCollisionDetector

    manifest = json.loads((run / 'manifest.json').read_text())
    cfg = manifest['config']
    cd = cfg['postprocess']['collision']
    source = FOUNDGRASP_ROOT / 'utils/collision_detector.py'
    old_hash = manifest.get('foundgrasp_runtime', {}).get('native_source_sha256', {}).get('utils/collision_detector.py')
    applied = cd.get('enabled', True) and not uses_standalone_foundgrasp(cfg)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    result = {'run': str(run.resolve()), 'shared_filter_was_enabled': applied,
              'native_source_sha256': source_hash,
              'source_matches_recording': old_hash == source_hash if old_hash else None,
              'collision_settings': cd, 'recorded_tcp_offset_mm_deg': cfg['robot']['tcp_offset_mm_deg'],
              'recorded_stroke_mm': cfg['gripper']['stroke_mm'], 'trials': []}
    for line_number, line in enumerate((run / 'delivery_events.jsonl').read_text().splitlines(), 1):
        event = json.loads(line)
        if event['type'] != 'trial_result':
            continue
        meta = event['metadata']
        prefix = run / meta['input_prefix']
        with np.load(str(prefix) + '_frame.npz', allow_pickle=False) as archive:
            frame = {key: archive[key] for key in archive.files}
        if 'T_base_cam' not in frame:
            raise ValueError(f'{prefix}: no capture-time camera pose; cannot audit execution geometry')
        row = np.asarray(meta['grasp_camera'])
        T_tcp = np.asarray(meta['T_base_tcp_grasp'])
        gap = min(meta['open_width_m'] * 1000 + cfg['gripper'].get('pre_open_margin_mm', 0),
                  cfg['gripper']['stroke_mm']) / 1000
        points = np.ascontiguousarray(backproject(frame['depth_m'], frame['K']), dtype=np.float64)
        det = ModelFreeCollisionDetector(points, voxel_size=cd['voxel_size_m'])
        command = command_grasp(row, frame['T_base_cam'], T_tcp, gap)
        variants = {name: check_native(det, candidate, cd, dims) for name, candidate, dims in (
            ('nominal_predicted', row, None), ('measured_predicted', row, dimensions),
            ('nominal_commanded', command, None), ('measured_commanded', command, dimensions))}
        raw = np.load(str(prefix) + '_raw_grasps.npy', allow_pickle=False)
        saved = np.load(str(prefix) + '_grasps.npy', allow_pickle=False)
        replay_cfg = copy.deepcopy(cfg)
        replay_cfg['postprocess']['collision']['backend'] = 'cpu'
        _, replay_counts = shared_filter(import_grasp_group()(raw), frame['depth_m'], frame['K'], replay_cfg)
        saved_counts = json.loads(Path(str(prefix) + '_metrics.json').read_text())['counts']
        Q = tool_points(points, frame['T_base_cam'], T_tcp)
        hit = fingers(Q, gap, **dimensions)
        stats = {'raw_points_inside': int(hit.sum()),
                 'raw_points_inside_1mm_inset': int(fingers(Q, gap, **dimensions, inset=.001).sum()),
                 'straight_sweep_raw_points_inside': int(fingers(Q, gap, **dimensions,
                     sweep=cfg['selection']['pre_grasp_offset_m']).sum())}
        for voxel in (.003, .005, .010):
            cloud = det if voxel == cd['voxel_size_m'] else ModelFreeCollisionDetector(points, voxel_size=voxel)
            local = tool_points(cloud.scene_points, frame['T_base_cam'], T_tcp)
            stats[f'points_inside_voxel_{voxel*1000:g}mm'] = int(fingers(local, gap, **dimensions).sum())
        # Sensitivity only: assumes today's measured tool was already installed
        # and that motor percentage maps linearly to the full physical opening.
        historical = T_tcp.copy()
        dz = (geometry_cfg['robot']['tcp_offset_mm_deg'][2] - cfg['robot']['tcp_offset_mm_deg'][2]) / 1000
        historical[:3, 3] += dz * historical[:3, 2]
        historical_gap = gap * geometry_cfg['gripper']['stroke_mm'] / cfg['gripper']['stroke_mm']
        hypothetical = fingers(tool_points(points, frame['T_base_cam'], historical), historical_gap, **dimensions)
        trial = {'cycle': meta['cycle'], 'event_line': line_number,
                 'frame': str(Path(str(prefix) + '_frame.npz').resolve()),
                 'control_outcome': event.get('control_outcome'), 'control_reason': event.get('control_reason'),
                 'delivery_detected': event.get('delivery_detected'),
                 'selected_grasp_in_saved_candidates': bool(np.any(np.all(saved == row, axis=1))),
                 'replay_collision_count_matches': replay_counts['collision_free'] == saved_counts['collision_free'],
                 'saved_counts': saved_counts,
                 'target_tcp_mm': (T_tcp[:3, 3] * 1000).tolist(),
                 'predicted_depth_mm': meta['predicted_depth_m'] * 1000,
                 'executed_insertion_mm': meta['executed_insertion_m'] * 1000,
                 'commanded_gap_mm': gap * 1000, 'checks': variants, 'finger_overlap': stats,
                 'same_tool_linear_gap_hypothesis': {'tcp_shift_mm': dz * 1000,
                     'gap_mm': historical_gap * 1000, 'raw_points_inside': int(hypothetical.sum())}}
        if execution_replay:
            trial['execution_replay'] = replay_execution(frame, saved, geometry_cfg, T_tcp, gap)
        if event.get('control_outcome') == 'abort':
            figure = output / f'{run.name}_cycle{meta["cycle"]:03d}.png'
            plot_case(figure, frame, row, T_tcp, gap, dimensions, points, hit,
                      f'{run.name[:15]} / cycle {meta["cycle"]} / recorded abort')
            trial['figure'] = str(figure.resolve())
        result['trials'].append(trial)
        print(f'{run.name[:15]} cycle {meta["cycle"]:02d}: {event.get("control_outcome")}; '
              f'old={variants["nominal_predicted"]["reject"]}, '
              f'measured/command={variants["measured_commanded"]["reject"]}, '
              f'finger points={stats["raw_points_inside"]}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--geometry-config', type=Path, default=ROOT / 'configs/base.yaml')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--execution-replay', action='store_true',
                        help='Replay current physical-finger selection with both reject/trim policies, without IK')
    args = parser.parse_args()
    import yaml
    cfg = yaml.safe_load(args.geometry_config.read_text())
    g = cfg['gripper']
    dimensions = dict(length=g['tip_length_mm']/1000, breadth=g['finger_width_mm']/1000,
                      thickness=(g['finger_thickness_mm']+g['pad_thickness_mm'])/1000)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        'scope': 'offline evidence audit; no live behavior change',
        'measured_finger_dimensions_m': dimensions,
        'geometry_config': str(args.geometry_config.resolve()),
        'execution_settings': cfg.get('execution_collision'),
        'selection_settings': cfg.get('selection'),
        'floor_settings': cfg.get('floor_limit'),
        'execution_source_sha256': {
            name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in ('efg/execution_geometry.py', 'efg/selection.py', 'efg/floor.py')},
        'limitations': [
            'Current measured dimensions are applied to historical commands; installed historical tool not recorded.',
            'Full-face pad envelope assumed; housing, camera, arm, and held-object collisions not evaluated.',
            'Native palm remains an approximation; finger-only counts are also reported.',
            'Internal learned refiner is not rerun; shared filter is replayed on its saved output.',
            'Success means control completed; delivery is a separate weight observation, neither proves no contact.',
            'A surface inside a volume is evidence of geometric overlap, not proof of the C31 cause.',
            'Occluded space, calibration error, scene motion, and physical compliance remain unresolved.',
            'Straight finger sweep is not a reconstruction of controller blending or closing/lift motion.',
            'No collision thresholds are tuned against these outcomes.'],
        'runs': [audit_run(run, dimensions, cfg, args.out,
                           execution_replay=args.execution_replay) for run in args.runs]}
    (args.out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(f'Saved {args.out / "report.json"}')


if __name__ == '__main__':
    main()
