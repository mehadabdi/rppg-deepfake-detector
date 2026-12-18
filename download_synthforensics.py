"""Download SynthForensics files from Hugging Face.

    python download_synthforensics.py           # split lists and a metadata sample
    python download_synthforensics.py videos    # the clips in splits/part2_clips.csv

SynthForensics (CC BY-NC 4.0) is gated on Hugging Face, so accept its conditions
on the dataset page first. The first run asks for a read token, which
huggingface_hub keeps in ~/.cache/huggingface for later runs. Files land in
data/synthforensics/, which is gitignored: the dataset's terms forbid
redistributing it.

`lists` downloads no video: the split files list every clip, and the metadata
of source videos 000-009 gives each generator's frame rate, resolution and
length. `videos` downloads the CRF 23 version of every clip in the Part 2 clip
list, plus the CRF 40 version of the test clips for the compression check.
Clips already on disk are skipped, so an interrupted download picks up where
it stopped.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi, get_token, hf_hub_download, login
from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, HfHubHTTPError
from huggingface_hub.utils import disable_progress_bars
from tqdm import tqdm

REPO_ID = "SynthForensics/SynthForensics"
ROOT_FILES = ("README.md", "croissant.json", "train.json", "val.json", "test.json")
MODES = ("T2V", "I2V")
SAMPLE_IDS = frozenset(f"{i:03d}" for i in range(10))
CLIP_LIST = Path("splits/part2_clips.csv")
WORKERS = 8
ATTEMPTS = 6


def ensure_login(api: HfApi) -> None:
    """Make sure a working token is stored, asking for one if not."""
    if get_token():
        try:
            api.whoami()
            return
        except HfHubHTTPError:
            print("The stored Hugging Face token was rejected.")
    token = getpass.getpass("Paste your Hugging Face read token (it won't show as you type): ").strip()
    if not token:
        sys.exit("No token entered.")
    login(token=token, skip_if_logged_in=False)


def metadata_sample(api: HfApi) -> list[str]:
    """Repo paths of the metadata files for the sample source videos, every generator and mode."""
    paths = []
    for mode in MODES:
        for entry in api.list_repo_tree(REPO_ID, f"{mode}/metadata", recursive=True, repo_type="dataset"):
            name = entry.path.rsplit("/", 1)[-1]
            if name.endswith(".json") and name.split("_", 1)[0] in SAMPLE_IDS:
                paths.append(entry.path)
    return sorted(paths)


def clip_paths() -> list[str]:
    """CRF 23 paths of every clip in the Part 2 list, plus CRF 40 paths of the test clips."""
    with CLIP_LIST.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["clip"] for r in rows] + [r["clip"].replace("/crf23/", "/crf40/")
                                         for r in rows if r["split"] == "test"]


def total_bytes(api: HfApi, paths: list[str]) -> int:
    return sum(info.size
               for start in range(0, len(paths), 200)
               for info in api.get_paths_info(REPO_ID, paths[start:start + 200], repo_type="dataset"))


def fetch(path: str, out: Path) -> None:
    """Download one file, backing off and retrying when the Hub rate-limits or a connection drops."""
    for attempt in range(ATTEMPTS):
        try:
            hf_hub_download(REPO_ID, path, repo_type="dataset", local_dir=out)
            return
        except (GatedRepoError, EntryNotFoundError):
            raise
        except Exception:
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(min(300, 10 * 2 ** attempt))


def download_lists(api: HfApi, out: Path) -> bool:
    files = [*ROOT_FILES, *metadata_sample(api)]
    for i, path in enumerate(files, 1):
        hf_hub_download(REPO_ID, path, repo_type="dataset", local_dir=out)
        print(f"\r{i}/{len(files)} files", end="", flush=True)
    print(f"\nSaved to {out}/")
    return True


def download_videos(api: HfApi, out: Path) -> bool:
    todo = [path for path in clip_paths() if not (out / path).exists()]
    if not todo:
        print("Every clip in the list is already downloaded.")
        return True
    size, free = total_bytes(api, todo), shutil.disk_usage(out).free
    print(f"{len(todo)} clips to download, {size / 1e9:.1f} GB ({free / 1e9:.0f} GB free on this disk).")
    if size > 0.9 * free:
        print("Not enough free space. Free some up and run this again.")
        return False
    input("Press Enter to start, or Ctrl+C to cancel... ")

    failed = []
    pool = ThreadPoolExecutor(WORKERS)
    futures = {pool.submit(fetch, path, out): path for path in todo}
    try:
        for future in tqdm(as_completed(futures), total=len(futures), unit="clip"):
            if future.exception():
                failed.append(futures[future])
    finally:
        pool.shutdown(cancel_futures=True)
    if failed:
        print(f"{len(failed)} of {len(todo)} clips failed, e.g. {failed[0]}. Run this again to retry just those.")
        return False
    print(f"Saved to {out}/")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Download SynthForensics files from Hugging Face.")
    parser.add_argument("what", nargs="?", choices=["lists", "videos"], default="lists")
    parser.add_argument("--out", type=Path, default=Path("data/synthforensics"),
                        help="download folder (default: %(default)s)")
    args = parser.parse_args()

    disable_progress_bars()
    api = HfApi()
    ensure_login(api)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        done = (download_videos if args.what == "videos" else download_lists)(api, args.out)
    except GatedRepoError:
        print(f"\nNo access yet. Accept the conditions at https://huggingface.co/datasets/{REPO_ID}, then run this again.")
        return 1
    except HfHubHTTPError as err:
        print(f"\nDownload failed: {err}")
        return 1
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
