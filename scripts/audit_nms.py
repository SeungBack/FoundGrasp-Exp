#!/usr/bin/env python3
"""Compare NMS variants on identical offline inference outputs; no devices.

Saved raw_grasps are after detector-internal NMS, so rerun each saved RGB-D
frame once with final NMS/top-k disabled. Leave decoder/refiner budget intact.
Apply alternative NMS/top-k to copies, then the same ROI/width/scene/floor
selection. This is a geometry audit, not an IK or physical-success experiment.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_execution_policy import cases
from efg.config import load_config
from efg.detectors import build_detector
from efg.execution_geometry import ExecutionScene
from efg.floor import load_floor_surface
from efg.paths import import_grasp_group
from efg.postprocess import mask_depth_to_roi, shared_filter
from efg.recording import write_manifest
from efg.roi import filter_roi
from efg.selection import select_grasp


VARIANTS = {
    'nms50mm_30deg_top50': (.05, 30., 50),
    'nms50mm_30deg_all': (.05, 30., 0),
    'nms20mm_15deg_top50': (.02, 15., 50),
    'nms10mm_10deg_top200': (.01, 10., 200),
    'no_nms_top50': (0., 0., 50),
    'no_nms_all': (0., 0., 0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--reuse-inference', action='store_true', help='Reuse this audit directory\'s saved pre-NMS arrays')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cfg['detector']['name'] = 'foundgrasp'
    cfg['detector']['foundgrasp'].update(nms=False, top_k=0)
    cfg['selection'].update(use_grasp_depth=True, approach_extra_m=0.)
    cfg['execution_collision']['insertion_policy'] = 'reject'
    detector = build_detector(cfg)
    write_manifest(cfg, args.out / 'manifest.json', detector=detector)
    report = dict(variants=VARIANTS, cases=[], errors=[],
                  limits=['One fresh inference per saved image, with seed 0. Historical arrays can differ.',
                          'NMS variants share that exact refined candidate array.',
                          'Decoder voxel reduction and refiner budget/layer selection are unchanged.',
                          'Final top-k and NMS varied separately; NMS disabled does not mean all possible grasps.',
                          'Current measured tool, no added insertion, unchanged 3mm scene clearance.',
                          'No IK/native controller check, hardware connection, or physical success measurement.'])
    floor = load_floor_surface(cfg['floor_limit']) if cfg['floor_limit']['enabled'] else None
    all_cases = list(cases(ROOT / 'outputs'))
    if args.limit:
        all_cases = all_cases[:args.limit]
    try:
        for number, (prefix, event) in enumerate(all_cases):
            try:
                with np.load(str(prefix) + '_frame.npz', allow_pickle=False) as archive:
                    frame = {key: archive[key] for key in ('rgb', 'depth_m', 'K', 'T_base_cam')}
                roi = cfg.get('scan_roi_px')
                depth = mask_depth_to_roi(frame['depth_m'], roi) if cfg['postprocess'].get('roi_depth_mask', True) else frame['depth_m']
                cache = args.out / f'{number:03d}_before_final_nms.npy'
                reused = args.reuse_inference and cache.exists()
                if reused:
                    raw = np.load(cache, allow_pickle=False)
                    inference_ms, refiner_stats = None, None
                else:
                    detector.torch.manual_seed(0)
                    np.random.seed(0)
                    if number == 0:
                        detector.detect(frame['rgb'], depth, frame['K'])
                        detector.torch.manual_seed(0)
                        np.random.seed(0)
                    started = time.perf_counter()
                    raw = detector.detect(frame['rgb'], depth, frame['K']).grasp_group_array.copy()
                    inference_ms = (time.perf_counter() - started) * 1000
                    refiner_stats = copy.deepcopy(getattr(detector.refiner, 'last_stats', None))
                    np.save(cache, raw)
                # The native NMS promotes float32 rows to float64 without changing values.
                ranks = {row.astype(np.float64).tobytes(): i for i, row in enumerate(raw)}
                scene = ExecutionScene.from_frame(frame['depth_m'], frame['K'], frame['T_base_cam'], cfg)
                item = dict(input=str(prefix.relative_to(ROOT)), control_outcome=event.get('control_outcome'),
                            raw_candidates=len(raw), positive_candidates=int(np.count_nonzero(raw[:, 0] > 0)),
                            inference_ms=inference_ms, inference_reused=reused, refiner=refiner_stats, variants={})
                for name, (distance, angle, limit) in VARIANTS.items():
                    group = import_grasp_group()(raw.copy())
                    t = time.perf_counter()
                    if distance:
                        group = group.nms(distance, np.radians(angle))
                    after_nms = len(group)
                    if limit:
                        group = group[:limit]
                    nms_ms = (time.perf_counter() - t) * 1000
                    group, counts = shared_filter(group, frame['depth_m'], frame['K'], cfg)
                    group = filter_roi(group, frame['K'], roi)
                    t = time.perf_counter()
                    selection = select_grasp(group, frame['T_base_cam'], cfg, robot=None,
                                             floor_map=floor, geometry_prepare=scene.prepare)
                    geometry_ms = (time.perf_counter() - t) * 1000
                    s = selection.selected
                    chosen = None if s is None else group.grasp_group_array[s.index]
                    item['variants'][name] = dict(after_nms=after_nms, after_topk=min(after_nms, limit) if limit else after_nms,
                        after_width_roi=len(group), nms_ms=nms_ms, geometry_ms=geometry_ms,
                        selected_raw_rank=None if chosen is None else ranks[chosen.astype(np.float64).tobytes()],
                        selected_score=None if s is None else s.score,
                        rejected=selection.rejected)
                report['cases'].append(item)
            except Exception as exc:
                report['errors'].append(dict(input=str(prefix), error=f'{type(exc).__name__}: {exc}'))
                print(f'ERROR {prefix}: {exc}', flush=True)
            if (number + 1) % 10 == 0 or number + 1 == len(all_cases):
                print(f'NMS audit {number+1}/{len(all_cases)}, errors {len(report["errors"])}', flush=True)
                (args.out / 'progress.json').write_text(json.dumps(dict(done=number+1, total=len(all_cases), errors=report['errors']), indent=2))
    finally:
        detector.close()
    summary = dict(cases=len(report['cases']), errors=len(report['errors']), variants={})
    for name in VARIANTS:
        rows = [c['variants'][name] for c in report['cases']]
        summary['variants'][name] = dict(
            scenes_with_candidate=sum(r['selected_raw_rank'] is not None for r in rows),
            lost_vs_no_nms=sum(c['variants'][name]['selected_raw_rank'] is None and c['variants']['no_nms_all']['selected_raw_rank'] is not None for c in report['cases']),
            median_after_nms=float(np.median([r['after_nms'] for r in rows])),
            median_after_width_roi=float(np.median([r['after_width_roi'] for r in rows])),
            median_nms_ms=float(np.median([r['nms_ms'] for r in rows])),
            median_geometry_ms=float(np.median([r['geometry_ms'] for r in rows])))
    report['summary'] = summary
    (args.out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    if report['errors']:
        raise SystemExit('Incomplete audit; see errors')


if __name__ == '__main__':
    main()
