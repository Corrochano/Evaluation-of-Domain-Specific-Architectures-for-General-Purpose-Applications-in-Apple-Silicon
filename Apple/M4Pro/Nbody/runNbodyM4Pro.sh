#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

python="${PYTHON:-python3}"
sizes="${SIZES:-256 512 1024 2048 4096 8192 12288 14336 16384}"
steps="${STEPS:-100}"
runtimes="${RUNS:-1}"
device="${DEVICE:-all}"
model_dir="${MODEL_DIR:-ML_models}"
validate="${VALIDATE:-0}"
powermetrics_dir="${POWERMETRICS_DIR:-powermetrics}"

if [[ ! "$steps" =~ ^[1-9][0-9]*$ ]]; then
    printf 'STEPS must be a positive integer.\n' >&2
    exit 2
fi
if [[ ! "$runtimes" =~ ^[1-9][0-9]*$ ]]; then
    printf 'RUNS must be a positive integer.\n' >&2
    exit 2
fi

case "$device" in
    cpu|gpu|ane|all) ;;
    *)
        printf 'DEVICE must be one of: cpu, gpu, ane, all.\n' >&2
        exit 2
        ;;
esac

if [[ "$validate" != 0 && "$validate" != 1 ]]; then
    printf 'VALIDATE must be 0 or 1.\n' >&2
    exit 2
fi

if [[ "$device" == all ]]; then
    devices=(cpu gpu ane)
else
    devices=("$device")
fi

read -r -a n_bodies_list <<< "$sizes"
if (( ${#n_bodies_list[@]} == 0 )); then
    printf 'SIZES must contain at least one particle count.\n' >&2
    exit 2
fi
for n_bodies in "${n_bodies_list[@]}"; do
    if [[ ! "$n_bodies" =~ ^[1-9][0-9]*$ ]]; then
        printf 'Each value in SIZES must be a positive integer (got "%s").\n' \
            "$n_bodies" >&2
        exit 2
    fi
done

mkdir -p "$model_dir"
mkdir -p "$powermetrics_dir"

if ! command -v sudo >/dev/null 2>&1; then
    printf '[ERROR] sudo is required to collect powermetrics data.\n' >&2
    exit 1
fi
if ! command -v powermetrics >/dev/null 2>&1; then
    printf '[ERROR] powermetrics is only available on macOS.\n' >&2
    exit 1
fi
sudo -v

powermetrics_pid=""
stop_powermetrics() {
    if [[ -n "$powermetrics_pid" ]]; then
        sudo kill -INT "$powermetrics_pid" >/dev/null 2>&1 || true
        wait "$powermetrics_pid" 2>/dev/null || true
        powermetrics_pid=""
    fi
}
trap stop_powermetrics EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_with_powermetrics() {
    local n_bodies="$1"
    local run_device="$2"
    local metrics_file="$powermetrics_dir/nbody_${n_bodies}_${run_device}.txt"
    local status=0

    printf '[INFO] Recording powermetrics to %s\n' "$metrics_file"
    sudo powermetrics \
        -i 100 \
        --samplers cpu_power \
        -a \
        --hide-cpu-duty-cycle \
        --show-usage-summary \
        --show-extra-power-info \
        --show-process-energy \
        > "$metrics_file" 2>&1 &
    powermetrics_pid=$!
    sleep 1
    if ! kill -0 "$powermetrics_pid" 2>/dev/null; then
        if ! wait "$powermetrics_pid"; then
            powermetrics_pid=""
            return 1
        fi
        powermetrics_pid=""
        printf '[ERROR] powermetrics exited before the benchmark started.\n' >&2
        return 1
    fi

    "$python" "$script_dir/infer_apple.py" \
        --n_bodies "$n_bodies" \
        --steps "$steps" \
        --runtimes "$runtimes" \
        --device "$run_device" \
        --model_dir "$model_dir" || status=$?

    stop_powermetrics
    return "$status"
}

for n_bodies in "${n_bodies_list[@]}"; do
    printf '\n[INFO] Creating N-Body model (%s bodies)\n' "$n_bodies"
    "$python" "$script_dir/model.py" \
        --n_bodies "$n_bodies" \
        --output_dir "$model_dir"

    needs_ane=false
    for run_device in "${devices[@]}"; do
        if [[ "$run_device" == ane ]]; then
            needs_ane=true
            break
        fi
    done
    if [[ "$needs_ane" == true ]]; then
        printf '\n[INFO] Converting N-Body model for Core ML (%s bodies)\n' \
            "$n_bodies"
        convert_args=(
            "$script_dir/convert_coreml.py"
            --n_bodies "$n_bodies"
            --model_dir "$model_dir"
        )
        if [[ "$validate" == 1 ]]; then
            convert_args+=(--validate)
        fi
        "$python" "${convert_args[@]}"
    fi

    for run_device in "${devices[@]}"; do
        printf '\n[INFO] Running N-Body (%s bodies, %s steps, %s runs, device: %s)\n' \
            "$n_bodies" "$steps" "$runtimes" "$run_device"
        run_with_powermetrics "$n_bodies" "$run_device"
    done
done

printf '\n+++ All requested N-Body models created and executed +++\n'
