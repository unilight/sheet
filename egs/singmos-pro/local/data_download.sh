#!/usr/bin/env bash
set -e

# Copyright 2024 Wen-Chin Huang
#  MIT License (https://opensource.org/licenses/MIT)

db=$1

# download dataset
cwd=`pwd`
if [ ! -e ${db}/singmos_pro.done ]; then
    mkdir -p ${db}
    cd ${db}

    git clone https://huggingface.co/datasets/TangRain/SingMOS-Pro
    mv SingMOS-Pro/* .
    rm -rf SingMOS-Pro/

    cd $cwd
    echo "Successfully finished download."
    touch ${db}/singmos_pro.done
else
    echo "Already exists. Skip download."
fi
