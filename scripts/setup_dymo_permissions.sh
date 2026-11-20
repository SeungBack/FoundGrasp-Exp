#!/usr/bin/env bash
# Install read-only access for the DYMO M25, without unplugging it.
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "관리자 권한이 필요합니다: sudo bash scripts/setup_dymo_permissions.sh" >&2
    exit 1
fi

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source_rule="$project_dir/configs/udev/70-dymo-m25.rules"
target_rule=/etc/udev/rules.d/70-dymo-m25.rules
getent group plugdev >/dev/null
if [[ -e "$target_rule" ]] && ! cmp -s "$source_rule" "$target_rule"; then
    echo "기존 규칙을 덮어쓰지 않습니다. 먼저 확인하세요: $target_rule" >&2
    exit 1
fi
install -m 0644 "$source_rule" "$target_rule"
udevadm control --reload-rules
for device in /sys/class/hidraw/hidraw*/device; do
    [[ -f "$device/uevent" ]] || continue
    while IFS= read -r entry; do
        if [[ "$entry" == 'HID_ID=0003:00000922:00008009' ]]; then
            udevadm trigger --action=change "${device%/device}"
            break
        fi
    done < "$device/uevent"
done
udevadm settle --timeout=5
echo "DYMO M25 읽기 권한 규칙 적용 완료 (plugdev 그룹)."
