"""Download the real videos Part 2 compares against, from FaceForensics++.

- every FF++ original in the SynthForensics splits, at c23
- the DFD originals listed in splits/part2_dfd_ids.txt, at c23
- the FF++ test-split originals at c40, for the compression check

Uses FaceForensics++'s own download script (download.py), which comes with
dataset access and isn't redistributed here. Videos already on disk are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest import mock

from make_part2_splits import read_dfd_list, split_clips

try:
    import download as ffpp
except ImportError:
    sys.exit("Put FaceForensics++'s download script (download.py) in this folder first.")

OUT = Path("data")


def base_url(server: str) -> str:
    """The URL FF++'s own script uses for this server."""
    with mock.patch.object(sys, "argv", ["download.py", str(OUT), "--server", server]):
        return ffpp.parse_args().base_url


def fetch(url: str, dataset: str, compression: str, names: list[str]) -> None:
    folder = f"{ffpp.DATASETS[dataset]}/{compression}/videos/"
    print(f"\n=== {dataset}, {compression}: {len(names)} videos ===")
    ffpp.download_files([f"{name}.mp4" for name in names], url + folder, str(OUT / folder))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the real videos Part 2 needs.")
    parser.add_argument("--server", default="EU2", help="FF++ download server (default: %(default)s)")
    args = parser.parse_args()

    splits = {name: split_clips(name) for name in ("train", "val", "test")}
    ffpp_ids = sorted(s for clips in splits.values() for s in clips if s.isdigit())
    test_ids = sorted(s for s in splits["test"] if s.isdigit())

    url = base_url(args.server)
    fetch(url, "original", "c23", ffpp_ids)
    fetch(url, "DeepFakeDetection_original", "c23", read_dfd_list())
    fetch(url, "original", "c40", test_ids)


if __name__ == "__main__":
    main()
