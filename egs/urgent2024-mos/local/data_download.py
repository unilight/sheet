#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright 2025 Wen-Chin Huang
#  MIT License (https://opensource.org/licenses/MIT)

from datasets import load_dataset
import soundfile as sf
import os
from tqdm import tqdm
import csv
import json

dataset = load_dataset("urgent-challenge/urgent2024_mos")
metadata = []

os.makedirs("wavs", exist_ok=True)

for line in tqdm(dataset["test"]):
    sample_id = line["id"]
    wav_path = os.path.join("wavs", sample_id + ".wav")
    audio = line["audio"]
    if not os.path.exists(wav_path):
        waveform = audio["array"]
        if waveform.ndim > 1:
            raise ValueError(
                f"Expected mono audio for sample {sample_id}, "
                f"got waveform shape {waveform.shape}"
            )
        sf.write(wav_path, waveform, audio["sampling_rate"])

    system_id = sample_id
    score = float(line["mos"])
    # Serialize explicitly so preparation can reliably recover every rating.
    raw_ratings = json.dumps([float(rating) for rating in line["raw_ratings"]])
    fs = audio["sampling_rate"]


    assert os.path.isfile(wav_path), f"{wav_path} does not exist."

    item = {
        "wav_path": wav_path,
        "score": score,
        "raw_ratings" : raw_ratings,
        "system_id": system_id,
        "sample_id": sample_id,
        "sampling_rate": fs,
    }

    metadata.append(item)

# write csv
print("Writing output csv file.")
fieldnames = [
    "wav_path",
    "system_id",
    "sample_id",
    "sampling_rate",
    "score",
    "raw_ratings",
]
with open("metadata.csv", "w", newline="") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    for line in metadata:
        writer.writerow(line)
