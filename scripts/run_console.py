#!/usr/bin/env python3
"""실제 실험 GUI. --simulate는 하드웨어 없이 같은 명령/저장 흐름을 검증합니다."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from efg.config import add_config_args, config_from_args
    from efg.experiment_console import ConsoleService, make_server

    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.set_defaults(config=str(ROOT / "configs" / "scale_pilot.yaml"))
    parser.add_argument("--simulate", action="store_true", help="로봇·카메라·저울을 연결하지 않는 모의 실행")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--output-dir", help="콘솔 기록 폴더 (기본 outputs/console 또는 console_simulated)")
    args = parser.parse_args()
    cfg = config_from_args(args)
    backend = "simulated" if args.simulate else "hardware"
    output = args.output_dir or ROOT / "outputs" / ("console_simulated" if args.simulate else "console")
    service = ConsoleService(cfg, output, backend=backend)
    server = None
    try:
        server = make_server(service, port=args.port)
        print(f"실험 콘솔: http://127.0.0.1:{server.server_port}/", flush=True)
        print("모의 실행 · 장비 미연결" if args.simulate else "실제 장비 모드 · 화면에서 시작을 눌러야 장비를 연결합니다", flush=True)
        print(f"자동 저장: {service.output_dir}", flush=True)
        server.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:
        print("\n콘솔 종료 · 진행 중인 시도는 판정을 마친 뒤 정지 요청")
    finally:
        if server:
            server.server_close()
        service.close()


if __name__ == "__main__":
    main()
