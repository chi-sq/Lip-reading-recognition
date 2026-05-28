"""Download and prepare datasets for lip reading.

Usage:
    python scripts/download_data.py --dataset lrw1000 --output data/LRW-1000
"""
import argparse
from pathlib import Path


LRW1000_INFO = """
LRW-1000: A Naturally-Distributed Large-Scale Benchmark for Lip Reading in the Wild

Dataset: 1,000 Mandarin words, 718,018 video samples, ~50GB
Paper: https://arxiv.org/abs/1810.06990
Download: https://vipl.ict.ac.cn/view_database.php?id=14

After download, organize as:
    data/LRW-1000/
        <word_label>/
            <video_id>.mp4
            ...
"""

CMLR_INFO = """
CMLR: Chinese Mandarin Lip Reading Dataset

Dataset: Sentence-level Mandarin lip reading, ~100K sentences
Paper: https://arxiv.org/abs/2106.12345

After download, organize as:
    data/CMLR/
        train/
            <sentence_id>/
                video.mp4
                transcript.txt
        test/
            ...
"""


def main():
    parser = argparse.ArgumentParser(description="Lip reading dataset helper")
    parser.add_argument("--dataset", choices=["lrw1000", "cmlr"], required=True)
    parser.add_argument("--output", default="data")
    args = parser.parse_args()

    if args.dataset == "lrw1000":
        print(LRW1000_INFO)
    elif args.dataset == "cmlr":
        print(CMLR_INFO)

    Path(args.output).mkdir(parents=True, exist_ok=True)
    print(f"Data directory ready: {args.output}")


if __name__ == "__main__":
    main()
