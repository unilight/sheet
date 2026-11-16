#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright 2026 Wen-Chin Huang
#  MIT License (https://opensource.org/licenses/MIT)

from datasets import load_dataset
import soundfile as sf
import os
from tqdm import tqdm
import csv
import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--metadata-only", action="store_true",
    help="Refresh ratings from remote Parquet columns, reusing existing waveforms.",
)
args = parser.parse_args()

if args.metadata_only:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, HfApi

    # Pin the revision so all shards come from the same dataset version.
    revision = HfApi().dataset_info("urgent-challenge/urgent2025-sqa").sha
    fs = HfFileSystem()
    root = f"datasets/urgent-challenge/urgent2025-sqa@{revision}"
    rows = []
    for path in tqdm(sorted(fs.glob(f"{root}/data/blind_test_mos/*.parquet")), desc="Reading metadata shards"):
        with fs.open(path, "rb", block_size=64 * 1024) as source:
            rows.extend(pq.ParquetFile(source).read(
                columns=["sample_id", "system_id", "mos", "raw_ratings"]
            ).to_pylist())
    if not rows:
        raise ValueError("No blind_test_mos metadata found")
    print(f"Refreshing metadata from revision {revision}")
else:
    rows = load_dataset("urgent-challenge/urgent2025-sqa", split="blind_test_mos")
metadata = []

os.makedirs("wavs", exist_ok=True)

for line in tqdm(rows):
    sample_id = line["sample_id"]
    system_id = line["system_id"]
    score = float(line["mos"])

    wav_path = os.path.join("wavs", system_id + "-" + sample_id + ".wav")
    if args.metadata_only and not os.path.isfile(wav_path):
        raise FileNotFoundError(wav_path)
    if not os.path.exists(wav_path):
        audio = line["audio"]
        waveform = audio["array"]
        if waveform.ndim > 1:
            raise ValueError(
                f"Expected mono audio for sample {sample_id} from system {system_id}, "
                f"got waveform shape {waveform.shape}"
            )
        sf.write(wav_path, waveform, audio["sampling_rate"])

    assert os.path.isfile(wav_path), f"{wav_path} does not exist."

    item = {
        "wav_path": wav_path,
        "score": score,
        "system_id": system_id,
        "sample_id": sample_id,
        "sampling_rate": sf.info(wav_path).samplerate,
        "raw_ratings": json.dumps([float(rating) for rating in line["raw_ratings"]]),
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
with open("metadata.csv.tmp", "w", newline="") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    for line in metadata:
        writer.writerow(line)

os.replace("metadata.csv.tmp", "metadata.csv")
