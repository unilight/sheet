#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright 2026 Wen-Chin Huang
#  MIT License (https://opensource.org/licenses/MIT)

"""Data preparation for SingMOS-Pro."""

import argparse
import csv
import json
import logging
import os
import random
import sys

import librosa
import soundfile as sf
from tqdm import tqdm


def process_split(sample_ids, score_data, args, split_name):
    """Processes a list of sample IDs, resamples audio if needed, and returns metadata."""
    metadata = []
    
    # Use tqdm to show a progress bar for audio processing/resampling
    for sample_id in tqdm(sample_ids, desc=f"Processing {split_name}"):
        if sample_id not in score_data:
            logging.warning(f"Sample ID {sample_id} not found in score JSON. Skipping.")
            continue

        item_data = score_data[sample_id]
        
        # Build original wav path
        complete_wav_path = os.path.join(args.wavdir, f"{sample_id}.wav")
        sys_id = item_data.get("sys_id", sample_id.split("-")[0])

        # Resampling logic
        if args.resample:
            # Check if resampling is actually necessary based on current sample rate
            if librosa.get_samplerate(complete_wav_path) != args.target_sampling_rate:
                resampled_wav_path = os.path.join(args.target_wavdir, f"{sample_id}.wav")
                
                # Resample and write if it doesn't exist yet
                if not os.path.isfile(resampled_wav_path):
                    if args.resample_backend == "librosa":
                        resampled_wav, _ = librosa.load(
                            complete_wav_path, sr=args.target_sampling_rate
                        )
                    sf.write(
                        resampled_wav_path,
                        resampled_wav,
                        samplerate=args.target_sampling_rate,
                    )
                # Update path to point to the resampled file
                complete_wav_path = resampled_wav_path

        # Construct row(s) based on average or raw scores
        if args.avg_score_only:
            row = {
                "wav_path": complete_wav_path,
                "system_id": sys_id,
                "sample_id": sample_id,
                "avg_score": item_data["score"]["mos"],
            }
            if args.domain_idx is not None:
                row["domain_idx"] = args.domain_idx
            metadata.append(row)
        else:
            # Unroll the individual listener scores
            for judge_id, score in zip(item_data["score"]["judges"], item_data["score"]["scores"]):
                row = {
                    "wav_path": complete_wav_path,
                    "system_id": sys_id,
                    "sample_id": sample_id,
                    "score": score,
                    "listener_id": judge_id,
                }
                if args.domain_idx is not None:
                    row["domain_idx"] = args.domain_idx
                metadata.append(row)
                
    return metadata


def write_csv(data, out_path, args):
    """Writes the processed metadata to a CSV file."""
    if not data:
        logging.warning(f"No data to write for {out_path}.")
        return

    fieldnames = ["wav_path", "system_id", "sample_id"]
    if args.avg_score_only:
        fieldnames.append("avg_score")
    else:
        fieldnames.extend(["score", "listener_id"])
    
    if args.domain_idx is not None:
        fieldnames.append("domain_idx")

    # Ensure output directory exists
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(out_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for line in data:
            writer.writerow(line)
    logging.info(f"Wrote {len(data)} rows to {out_path}.")


def main():
    """Run data preprocessing."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split-json", required=True, type=str, help="Path to the JSON file with train/test splits."
    )
    parser.add_argument(
        "--score-json", required=True, type=str, help="Path to the JSON file with scores and metadata."
    )
    parser.add_argument(
        "--wavdir", required=True, type=str, help="Directory of the original waveform files."
    )
    parser.add_argument(
        "--out", required=True, type=str, help="Output CSV file path."
    )
    parser.add_argument(
        "--setname", required=True, type=str, choices=["train", "dev", "test1", "test2", "test3"], help="Which set to process."
    )
    parser.add_argument(
        "--domain-idx", type=int, default=None, help="Domain ID."
    )
    parser.add_argument(
        "--avg-score-only", action="store_true", help="Generate average score only."
    )
    parser.add_argument(
        "--dev-ratio", type=float, default=0.1, help="Ratio of training data to use for dev set."
    )
    parser.add_argument(
        "--seed", type=int, default=1337, help="Random seed for train/dev splitting reproducibility."
    )
    
    # Resampling arguments
    parser.add_argument(
        "--resample", action="store_true", help="Whether to perform resampling."
    )
    parser.add_argument(
        "--target-sampling-rate", type=int, help="Target sampling rate."
    )
    parser.add_argument(
        "--resample-backend", type=str, default="librosa", choices=["librosa"], help="Resample backend."
    )
    parser.add_argument(
        "--target-wavdir", type=str, help="Directory for the resampled waveform files."
    )
    args = parser.parse_args()

    # set logger
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s",
    )

    # Validate resampling arguments and create directories
    if args.resample:
        if not args.target_wavdir or not args.target_sampling_rate:
            parser.error("--target-wavdir and --target-sampling-rate are required if --resample is set.")
        os.makedirs(args.target_wavdir, exist_ok=True)

    logging.info("Reading JSON files.")
    with open(args.split_json, "r") as f:
        splits = json.load(f)
    with open(args.score_json, "r") as f:
        score_data = json.load(f).get("utterance", {}) 

    logging.info("Aggregating training pools and making splits.")
    train_pool = []
    
    # Merge all training data from p1 to p5
    partitions = ["singmospro-p1", "singmospro-p2", "singmospro-p3", "singmospro-p4", "singmospro-p5"]
    for p in partitions:
        train_pool.extend(splits.get(p, {}).get("train", []))

    # Perform the split globally to ensure the seed operates consistently
    random.seed(args.seed)
    random.shuffle(train_pool)
    num_dev = int(len(train_pool) * args.dev_ratio)
    dev_list = train_pool[:num_dev]
    train_list = train_pool[num_dev:]

    # Create the test splits
    test1_list = splits.get("singmospro-p1", {}).get("test", [])
    test2_list = splits.get("singmospro-p2", {}).get("test", [])
    test3_list = splits.get("singmospro-p3", {}).get("test", [])

    # Select the target list based on the setname argument
    if args.setname == "train":
        target_list = train_list
    elif args.setname == "dev":
        target_list = dev_list
    elif args.setname == "test1":
        target_list = test1_list
    elif args.setname == "test2":
        target_list = test2_list
    elif args.setname == "test3":
        target_list = test3_list

    if not target_list:
        logging.warning(f"The selected set '{args.setname}' resulted in an empty list.")
        return

    logging.info(f"Preparing {args.setname} ({len(target_list)} unique samples)...")
    metadata = process_split(target_list, score_data, args, split_name=args.setname)
    
    # Sort metadata by wav_path for deterministic final CSV output
    metadata.sort(key=lambda x: x["wav_path"])
    
    write_csv(metadata, args.out, args)


if __name__ == "__main__":
    main()