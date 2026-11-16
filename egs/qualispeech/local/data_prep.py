#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright 2025 Wen-Chin Huang
#  MIT License (https://opensource.org/licenses/MIT)

"""Data preparation for QualiSpeech."""

import argparse
from collections import defaultdict
import csv
from distutils.util import strtobool
import logging
import os
import sys

import numpy as np
from tqdm import tqdm


# The following function(s) is(are) the same as in sheet.utils.utils
# copied here for installation-free data preparation
def read_csv(path, dict_reader=False, lazy=False):
    with open(path, newline="") as csvfile:
        if dict_reader:
            reader = csv.DictReader(csvfile)
            fieldnames = reader.fieldnames
        else:
            reader = csv.reader(csvfile)
            fieldnames = None

        if lazy:
            contents = reader
        else:
            contents = [line for line in reader]

    return contents, fieldnames


def str2bool(value: str) -> bool:
    return bool(strtobool(value))


def main():
    """Run data preprocessing."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--original-path",
        required=True,
        type=str,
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
        "--avg-score-only",
        action="store_true",
        help=("generate average score only. set for test set preparation."),
    )
    args = parser.parse_args()

    # set logger
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s",
    )

    # read csv
    logging.info("Reading original csv file.")
    filelist, _ = read_csv(args.original_path, dict_reader=True)

    # prepare. each line looks like this:
    # id,Speed,Naturalness,Background noise,Distortion,Listening effort,Continuity,Overall quality,Feeling of voice,Noise Description,Distortion description,Unnatural pause,Natural language description
    # sys01tts-0000000.wav,2,5,5,5,5,5,5,...
    logging.info("Preparing metadata.")
    metadata = []
    for line in tqdm(filelist, desc="Preparing metadata"):
        if len(line) == 0:
            continue
        sample_id = line["id"].replace(".wav", "")
        system_id = line["id"].replace(".wav", "").split("-")[0]
        wav_path = os.path.join(args.wavdir, line["id"])
        assert os.path.isfile(wav_path), f"Waveform file {wav_path} does not exist."
        score = int(line["Overall quality"])
        item = {
            "wav_path": wav_path,
            "score": score,
            "system_id": system_id,
            "sample_id": sample_id,
        }
        metadata.append(item)

    # write csv
    logging.info("Writing output csv file.")
    fieldnames = [
        "wav_path",
        "system_id",
        "sample_id",
    ]
    fieldnames.append("score")
    with open(args.out, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for line in metadata:
            writer.writerow(line)


if __name__ == "__main__":
    main()
