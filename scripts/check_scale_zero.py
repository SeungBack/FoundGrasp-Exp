#!/usr/bin/env python3
"""One automatic UNDER_ZERO recovery check, with no robot connection or motion.

Requests device zero once only after persistent UNDER_ZERO; preserves raw
reports and requires a new normal 0 g window. Run between robot experiments.
The current load on the scale becomes zero; no delivery verdict is made here.
"""
import argparse
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from efg.delivery import DeliveryPilot
from efg.experiment_runner import EquipmentLease


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device')
    parser.add_argument('--timeout', type=float, default=10.)
    args = parser.parse_args()
    out = (Path(__file__).resolve().parents[1] / 'outputs/scale_zero' /
           datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    settings = dict(min_increase_g=1., timeout_s=args.timeout, device=args.device,
                    auto_zero_under_zero=True,
                    stability=dict(window_s=1, min_samples=2, tolerance_g=2, max_gap_s=1.5))
    with EquipmentLease(), DeliveryPilot(settings, out, source='manual') as pilot:
        print(f'자동 영점 점검 기록: {out}', flush=True)
        weight = pilot.begin({'purpose': 'under_zero_recovery_only'})
        print(f"기준 무게 {weight['weight_g']:.3f} g · "
              + ('자동 영점 후 0 g 확인됨' if weight.get('auto_zero_verified')
                 else '정상 기준 무게 확보 · 영점 명령 불필요'), flush=True)
        pilot.finish('not_executed', reason='scale_only_check', measure=False)


if __name__ == '__main__':
    main()
