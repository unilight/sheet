#!/usr/bin/env bash
set -e

# Copyright 2025 Wen-Chin Huang
#  MIT License (https://opensource.org/licenses/MIT)

db=$1
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -e "${db}/urgent2024-mos.done" ]; then
    mkdir -p -- "${db}"
    cd -- "${db}"
    HF_DATASETS_CACHE="$PWD" "${script_dir}/data_download.py"
    echo "Successfully finished download."
    touch urgent2024-mos.done
else
    echo "Already exists. Skip download."
fi
