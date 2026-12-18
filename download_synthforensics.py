"""Download the SynthForensics split lists and a sample of per-video metadata.

SynthForensics (CC BY-NC 4.0) is gated on Hugging Face, so accept its conditions
on the dataset page first. The first run asks for a read token, which
huggingface_hub keeps in ~/.cache/huggingface for later runs. Files land in
data/synthforensics/, which is gitignored: the dataset's terms forbid
redistributing it.

No video is downloaded. The split files list every clip, and the metadata of
source videos 000-009 gives each generator's frame rate, resolution and length.

    python download_synthforensics.py
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

from huggingface_hub import HfApi, get_token, hf_hub_download, login
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from huggingface_hub.utils import disable_progress_bars

REPO_ID = "SynthForensics/SynthForensics"
ROOT_FILES = ("README.md", "croissant.json", "train.json", "val.json", "test.json")
MODES = ("T2V", "I2V")
SAMPLE_IDS = frozenset(f"{i:03d}" for i in range(10))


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the SynthForensics split lists and a metadata sample.")
    parser.add_argument("--out", type=Path, default=Path("data/synthforensics"),
                        help="download folder (default: %(default)s)")
    args = parser.parse_args()

    disable_progress_bars()
    api = HfApi()
    ensure_login(api)
    try:
        files = [*ROOT_FILES, *metadata_sample(api)]
        for i, path in enumerate(files, 1):
            hf_hub_download(REPO_ID, path, repo_type="dataset", local_dir=args.out)
            print(f"\r{i}/{len(files)} files", end="", flush=True)
    except GatedRepoError:
        print(f"\nNo access yet. Accept the conditions at https://huggingface.co/datasets/{REPO_ID}, then run this again.")
        return 1
    except HfHubHTTPError as err:
        print(f"\nDownload failed: {err}")
        return 1
    print(f"\nSaved to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
