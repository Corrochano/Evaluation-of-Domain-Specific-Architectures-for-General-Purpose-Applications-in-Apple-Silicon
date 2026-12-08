#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

python="${PYTHON:-python3}"
sizes="${SIZES:-256 512 1024 2048 4096 8192 12288 14336 16384}"
steps="${STEPS:-100}"
device="${DEVICE:-all}"
model_dir="${MODEL_DIR:-ML_models}"
validate="${VALIDATE:-0}"

if [[ ! "$steps" =~ ^[1-9][0-9]*$ ]]; then
    printf 'STEPS must be a positive integer.\n' >&2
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

for n_bodies in "${n_bodies_list[@]}"; do
    printf '\n[INFO] Creating N-Body model (%s bodies)\n' "$n_bodies"
    "$python" "$script_dir/model.py" \
        --n_bodies "$n_bodies" \
        --output_dir "$model_dir"

    if [[ "$device" == ane || "$device" == all ]]; then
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

    printf '\n[INFO] Running N-Body (%s bodies, %s steps, device: %s)\n' \
        "$n_bodies" "$steps" "$device"
    "$python" "$script_dir/infer_apple.py" \
        --n_bodies "$n_bodies" \
        --steps "$steps" \
        --device "$device" \
        --model_dir "$model_dir"
done

printf '\n+++ All requested N-Body models created and executed +++\n'
