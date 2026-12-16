#!/usr/bin/env bash
set -e

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python3}"
device=npu:2
offline=0
expect_device=0
for arg in "$@"; do
    if [[ "$expect_device" == 1 ]]; then
        device="$arg"
        expect_device=0
    else
        case "$arg" in
            --device) expect_device=1 ;;
            --device=*) device="${arg#--device=}" ;;
            --dry-run|--report-only|--help|-h) offline=1 ;;
        esac
    fi
done
if [[ "$offline" == 0 && "$device" == npu* ]]; then
    ascend_env="${ASCEND_ENV_SCRIPT:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
    if [[ -r "$ascend_env" ]]; then
        source "$ascend_env"
    fi
    driver_lib="${ASCEND_DRIVER_LIB_DIR:-/usr/local/Ascend/driver/lib64}"
    if [[ -d "$driver_lib" ]]; then
        export LD_LIBRARY_PATH="$driver_lib:$driver_lib/common:$driver_lib/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi
exec "$python_bin" -B -u "$root/i1_tonight.py" "$@"
