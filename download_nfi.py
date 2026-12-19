"""Download the NFI's synthetic portrait videos for the external check.

    python download_nfi.py

The Netherlands Forensic Institute's 127 text-to-video portrait clips (Kling,
Luma, Pika, PixVerse, Runway and Sora; CC BY-SA 4.0) are the commercial set the
Part 2 protocol names for the external check. Every clip is copied into
data/external/generated/ as <generator>_<file>.mp4, none left out, and the
dataset card, the annotations and a SHA-256 list of the clips stay in
data/external/nfi/ with the revision that was downloaded. Like all data, none of
it is committed.

Credit: Netherlands Forensic Institute, synthetic-portrait-videos (CC BY-SA 4.0),
https://huggingface.co/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import GatedRepoError

from download_synthforensics import ensure_login

REPO_ID = "NetherlandsForensicInstitute/synthetic-portrait-videos"
RAW = Path("data/external/nfi")
OUT = Path("data/external/generated")
PATTERNS = ["fake/**", "annotations.json", "README.md"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(api: HfApi) -> str:
    """Download the current snapshot into RAW and return its revision."""
    revision = api.dataset_info(REPO_ID).sha
    snapshot_download(REPO_ID, repo_type="dataset", revision=revision, local_dir=RAW, allow_patterns=PATTERNS)
    return revision


def main() -> int:
    api = HfApi()
    try:
        revision = fetch(api)
    except GatedRepoError:
        ensure_login(api)
        try:
            revision = fetch(api)
        except GatedRepoError:
            print(f"Accept the dataset's conditions at https://huggingface.co/datasets/{REPO_ID}, then run me again.")
            return 1

    clips = sorted((RAW / "fake").glob("*/*.mp4"))
    if not clips:
        print(f"No clips came down from {REPO_ID}.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for clip in clips:
        generator = clip.parent.name.removesuffix("_SYN")
        target = OUT / f"{generator}_{clip.name}"
        if not target.exists():
            shutil.copy2(clip, target)
        rows.append({"clip": target.name, "generator": generator, "source": clip.relative_to(RAW).as_posix(),
                     "bytes": target.stat().st_size, "sha256": sha256(target)})

    with (RAW / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RAW / "REVISION").write_text(revision + "\n")
    counts = Counter(r["generator"] for r in rows)
    print(f"{len(rows)} clips in {OUT} (revision {revision[:7]}): " +
          ", ".join(f"{g} {n}" for g, n in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
