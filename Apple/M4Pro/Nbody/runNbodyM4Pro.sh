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
results_dir="${RESULTS_DIR:-$script_dir}"
powermetrics_dir="${POWERMETRICS_DIR:-$results_dir/powermetrics}"
cpu_dtypes="${CPU_DTYPES:-fp16 fp32}"
gpu_dtypes="${GPU_DTYPES:-fp16 fp32}"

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

read -r -a cpu_dtype_list <<< "$cpu_dtypes"
read -r -a gpu_dtype_list <<< "$gpu_dtypes"
validate_dtypes() {
    local setting="$1"
    shift
    if (( $# == 0 )); then
        printf '%s must contain at least one precision.\n' "$setting" >&2
        exit 2
    fi
    for dtype in "$@"; do
        if [[ "$dtype" != fp16 && "$dtype" != fp32 ]]; then
            printf '%s values must be fp16 or fp32 (got "%s").\n' \
                "$setting" "$dtype" >&2
            exit 2
        fi
    done
}
if [[ "$device" == cpu || "$device" == all ]]; then
    validate_dtypes CPU_DTYPES "${cpu_dtype_list[@]}"
fi
if [[ "$device" == gpu || "$device" == all ]]; then
    validate_dtypes GPU_DTYPES "${gpu_dtype_list[@]}"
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
mkdir -p "$results_dir"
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
    local run_dtype="$3"
    local metrics_file="$powermetrics_dir/nbody_${n_bodies}_${run_device}_${run_dtype}.txt"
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

    local infer_args=(
        "$script_dir/infer_apple.py"
        --n_bodies "$n_bodies"
        --steps "$steps"
        --runtimes "$runtimes"
        --device "$run_device"
        --dtype "$run_dtype"
        --model_dir "$model_dir"
        --results_dir "$results_dir"
    )
    "$python" "${infer_args[@]}" || status=$?

    stop_powermetrics
    return "$status"
}

for n_bodies in "${n_bodies_list[@]}"; do
    printf '\n[INFO] Creating N-Body model (%s bodies)\n' "$n_bodies"
    "$python" "$script_dir/model.py" \
        --n_bodies "$n_bodies" \
        --output_dir "$model_dir"

    need_fp16=false
    need_fp32=false
    for run_device in "${devices[@]}"; do
        case "$run_device" in
            cpu) run_dtypes=("${cpu_dtype_list[@]}") ;;
            gpu) run_dtypes=("${gpu_dtype_list[@]}") ;;
            ane) run_dtypes=(fp16) ;;
        esac
        for run_dtype in "${run_dtypes[@]}"; do
            if [[ "$run_dtype" == fp16 ]]; then
                need_fp16=true
            else
                need_fp32=true
            fi
        done
    done
    model_dtypes=()
    if [[ "$need_fp16" == true ]]; then
        model_dtypes+=(fp16)
    fi
    if [[ "$need_fp32" == true ]]; then
        model_dtypes+=(fp32)
    fi
    for model_dtype in "${model_dtypes[@]}"; do
        printf '\n[INFO] Converting N-Body model for Core ML (%s bodies, %s)\n' \
            "$n_bodies" "$model_dtype"
        convert_args=(
            "$script_dir/convert_coreml.py"
            --n_bodies "$n_bodies"
            --model_dir "$model_dir"
            --dtype "$model_dtype"
        )
        if [[ "$validate" == 1 ]]; then
            convert_args+=(--validate)
        fi
        "$python" "${convert_args[@]}"
    done

    for run_device in "${devices[@]}"; do
        case "$run_device" in
            cpu) run_dtypes=("${cpu_dtype_list[@]}") ;;
            gpu) run_dtypes=("${gpu_dtype_list[@]}") ;;
            ane) run_dtypes=(fp16) ;;
        esac
        for run_dtype in "${run_dtypes[@]}"; do
            printf '\n[INFO] Running N-Body (%s bodies, %s steps, %s runs, Core ML compute units: %s, precision: %s)\n' \
                "$n_bodies" "$steps" "$runtimes" "$run_device" "$run_dtype"
            run_with_powermetrics "$n_bodies" "$run_device" "$run_dtype"
        done
    done
done

printf '\n+++ All requested N-Body models created and executed +++\n'
