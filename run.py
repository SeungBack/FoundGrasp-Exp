#!/usr/bin/env python3
"""exp_foundgrasp — 파지-이적재 데모 실행.

  python run.py                 # base.yaml의 횟수 제한으로 파지·이송 (현재 최대 10회)
  python run.py --gui           # 브라우저 GUI (시작 버튼을 눌러야 장비 연결)
  python run.py --dry-run       # 스캔·검출·선정 1회 (로봇/그리퍼 미사용)
  python run.py --recover-c31   # 현장 확인 후 C31만 1회 해제, 이동 없이 종료

모든 동작 옵션은 configs/base.yaml 에 있다. 실행 시 일시 변경은 --set:
  python run.py --set floor_limit.enabled=true --set live.enabled=false
다른 검출기 선택: --grasp-detector anygrasp (실행 설정은 같은 base.yaml 사용)
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from efg.config import add_config_args, config_from_args  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="브라우저 실험 GUI 열기")
    mode.add_argument("--confirm", action="store_true", help="pre-grasp에서 정지하고 접근 확인")
    mode.add_argument("--dry-run", action="store_true",
                    help="스캔·검출·선정 1회, 로봇/그리퍼 미사용")
    mode.add_argument("--recover-c31", action="store_true",
                    help="정지 원인 해소를 확인한 뒤 C31만 1회 해제하고 종료 (이동 없음)")
    ap.add_argument("--verbose", action="store_true",
                    help="모델 초기화·refiner·필터·모션 진단 상세 출력")
    # Maintenance-only console options, retained for existing offline workflows.
    ap.add_argument("--simulate", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--output-dir", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if not args.gui and (args.simulate or args.port is not None or args.output_dir is not None):
        ap.error("--simulate, --port, --output-dir는 --gui와 함께 사용하세요")

    cfg = config_from_args(args)
    if args.verbose:
        cfg.setdefault("output", {})["verbose"] = True

    if args.gui:
        from efg.experiment_console import serve_console
        return serve_console(cfg, simulate=args.simulate,
                             port=8766 if args.port is None else args.port,
                             output_dir=args.output_dir)

    from efg.robot_status import RobotSetupError
    try:
        if args.recover_c31:
            from efg.robot_recovery import recover_c31
            recover_c31(cfg)
            return 0
        if args.dry_run:
            cfg.setdefault('_console', {})['mode'] = 'inference'
        from efg.experiment_runner import run_experiment
        from efg.paths import PROJECT_ROOT
        run_dir = (Path(cfg.get('output', {}).get('dir', PROJECT_ROOT / 'outputs'))
                   / 'runs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / 'config.json').write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        settings = cfg.get('_console', {})
        limit = (settings.get('limits') or {}).get('max_attempts')
        print(f"실행 기록: {run_dir}\n설정: {cfg['_config_path']}\n"
              f"실행 모드: {settings.get('mode', 'once')} · 시도 한도: {limit or '없음'}",
              flush=True)
        return run_experiment(cfg, run_dir, auto=not args.confirm)
    except RobotSetupError as exc:
        print(f"\n[로봇 시작 실패] {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    raise SystemExit(main())
