#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright 2025 Wen-Chin Huang
#  MIT License (https://opensource.org/licenses/MIT)

"""Data preparation for the URGENT2024-MOS corpus."""

import argparse
import json
import csv
import logging
import os
import random
import sys
import soundfile as sf
import librosa
from tqdm import tqdm

from sheet.utils import read_csv


def main():
    """Run training process."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--original-path",
        required=True,
        help=("original csv file path."),
    )
    parser.add_argument(
        "--wavdir",
        required=True,
        type=str,
        help=(
            "directory of the waveform files. This is needed because wav paths in BVCC metadata files do not contain the wav directory."
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        type=str,
        help=("output csv file path."),
    )
    parser.add_argument(
        "--setname",
        required=True,
        type=str,
        choices=["train", "dev", "test"],
        help=(
            "setname. Since there is no dev set, we need to randomly sample dev set on our own."
        ),
    )
    parser.add_argument(
        "--dev_ratio",
        default=0.1,
        type=float,
        help=("The ratio of the dev set. Default: 0.1"),
    )
    parser.add_argument(
        "--seed",
        default=1337,
        type=int,
        help=("Random seed. This is used to get consistent random sampling results."),
    )
    parser.add_argument(
        "--resample",
        action="store_true",
        help=("whether to perform resampling or not."),
    )
    parser.add_argument(
        "--target-sampling-rate",
        type=int,
        help=("target sampling rate."),
    )
    parser.add_argument(
        "--resample-backend",
        type=str,
        default="librosa",
        choices=["librosa"],
        help=("resample backend."),
    )
    parser.add_argument(
        "--target-wavdir",
        type=str,
        help=("directory of the resampled waveform files."),
    )
    parser.add_argument(
        "--individual-ratings",
        action="store_true",
        help="Write one row per raw rating with an utterance-local pseudo listener ID.",
    )
    args = parser.parse_args()

    # set logger
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s",
    )

    random.seed(args.seed)

    # make resampled dir
    if args.resample:
        os.makedirs(args.target_wavdir, exist_ok=True)

    # read csv
    metadata = []
    logging.info(f"Reading original csv file {args.original_path}")
    filelist, _ = read_csv(args.original_path, dict_reader=True)

    # prepare. each line looks like this:
    # wav_path,system_id,sample_id,score,raw_ratings
    for line in tqdm(filelist):
        if len(line) == 0:
            continue
        sample_id = os.path.basename(line["wav_path"]).replace(".wav", "")
        system_id = sample_id  # no system ID information
        complete_wav_path = os.path.join(args.wavdir, line["wav_path"])
        score = float(line["score"])
        
        # if resample and resample is necessary
        if (
            args.resample
            and librosa.get_samplerate(complete_wav_path) != args.target_sampling_rate
        ):
            resampled_wav_path = os.path.join(args.target_wavdir, sample_id + ".wav")
            # resample and write if not exist yet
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
            complete_wav_path = resampled_wav_path

        item = {
            "wav_path": complete_wav_path,
            "score": score,
            "system_id": system_id,
            "sample_id": sample_id,
        }
        if line.get("raw_ratings"):
            item["raw_ratings"] = line["raw_ratings"]
        metadata.append(item)

    # shuffle and split
    random.shuffle(metadata)
    dev_num = int(len(metadata) * args.dev_ratio)
    if args.setname == "train":
        metadata = metadata[dev_num:]
    elif args.setname == "dev":
        metadata = metadata[:dev_num]

    metadata.sort(key=lambda x: x["wav_path"])

    if args.individual_ratings:
        rating_metadata = []
        for item in metadata:
            if not item.get("raw_ratings"):
                raise ValueError(f"Missing raw_ratings for {item['sample_id']}")
            ratings = json.loads(item["raw_ratings"])
            if not isinstance(ratings, list) or not ratings:
                raise ValueError(f"raw_ratings must be a nonempty list: {item['sample_id']}")
            for index, rating in enumerate(ratings, start=1):
                if isinstance(rating, bool) or not isinstance(rating, (int, float)) or rating not in (1, 2, 3, 4, 5):
                    raise ValueError(f"Invalid categorical rating {rating!r}: {item['sample_id']}")
                # Do not repeat raw_ratings: the individual score rows are the targets.
                row = {key: value for key, value in item.items() if key != "raw_ratings"}
                row["score"] = int(rating)
                row["listener_id"] = f"{item['sample_id']}_listener{index}"
                rating_metadata.append(row)
        metadata = rating_metadata

    # write csv
    logging.info("Writing output csv file.")
    fieldnames = ["wav_path", "system_id", "sample_id", "score"]
    fieldnames.append("listener_id" if args.individual_ratings else "raw_ratings")
    with open(args.out, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for line in metadata:
            writer.writerow(line)


if __name__ == "__main__":
    main()
