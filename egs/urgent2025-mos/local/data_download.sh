#!/usr/bin/env bash
set -e

# Copyright 2026 Wen-Chin Huang
#  MIT License (https://opensource.org/licenses/MIT)

db=$1

# download dataset
cwd=`pwd`
if [ ! -e ${db}/urgent2025-mos.done ]; then
    mkdir -p ${db}
    cd ${db}
    HF_DATASETS_CACHE=${db} ${cwd}/local/data_download.py
    cd $cwd
    echo "Successfully finished download."
    touch ${db}/urgent2025-mos.done
else
    if ! head -n 1 "${db}/metadata.csv" | grep -q raw_ratings; then
        cd "${db}"
        HF_DATASETS_CACHE="${db}" "${cwd}/local/data_download.py" --metadata-only
        cd "$cwd"
        echo "Successfully refreshed individual ratings."
    else
        echo "Already exists. Skip download."
    fi
fi
