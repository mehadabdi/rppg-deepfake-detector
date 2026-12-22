"""Cut the game's clips into web/public/clips/ and write web/src/data/game.json.

The game draws on the first 4 seconds of 22 clips from the outside check, the
same 4 seconds the detectors scored: 11 AI clips and 11 real ones. They were
picked by eye to be hard to call: AI clips that look like ordinary footage, with
steady heads, little hand movement and nothing glitching, and real clips that
look produced, posed or too smooth. The detector's scores played no part in the
choice. Luma isn't in the game because its clips carry the generator's logo or
burned-in captions, which would give the answer away.

Every clip is center-cropped to 16:9, scaled to 854x480 and kept at its own
frame rate, except that a clip above 30 fps is halved, so smoothness doesn't
give anything away either. Sora clips are cropped a little tighter to leave out
the mark in their corner. Clips from an earlier pick are removed.

    python web/scripts/make_game_clips.py [--source data/external]

Needs ffmpeg, the clips and results/part2/external_report.json.
"""

import argparse
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "results/part2/external_report.json"
CLIPS = ROOT / "web/public/clips"
GAME = ROOT / "web/src/data/game.json"
SECONDS = 4
SIZE = (854, 480)

GENERATED = ["Sora_5", "Sora_11", "Sora_17", "KlingAI_3", "KlingAI_6", "KlingAI_9", "KlingAI_13", "KlingAI_17",
             "PixVerse_13", "Runway_8", "Runway_16"]
REAL = ["6371970", "6943924", "7507181", "7586536", "8217048", "8489231", "8626640", "8731389", "13634958", "16526749",
        "17485070"]
GENERATORS = {"Sora": "Sora", "KlingAI": "Kling", "Pika": "Pika", "PixVerse": "PixVerse", "Runway": "Runway"}
TIGHTER = {"Sora": "crop=iw*0.9:ih*0.9:(iw-ow)/2:0"}  # the mark sits in the bottom tenth
CREDIT = {"ai": "Collected by the Netherlands Forensic Institute", "real": "From Pexels"}


def frame_rate(path: Path) -> Fraction:
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    return Fraction(rate)


def cut(source: Path, out: Path) -> None:
    """The first 4 seconds, center-cropped to 16:9 and scaled down, without sound."""
    rate = frame_rate(source)
    filters = ["crop=w='min(iw,ih*16/9)':h='min(ih,iw*9/16)'"]
    if (generator := source.stem.split("_")[0]) in TIGHTER:
        filters.append(TIGHTER[generator])
    filters.append(f"scale={SIZE[0]}:{SIZE[1]}:flags=lanczos")
    if rate > 30:
        filters.append(f"fps={rate / 2}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-t", str(SECONDS), "-an",
                    "-map_metadata", "-1",
                    "-vf", ",".join(filters), "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=ROOT / "data/external",
                        help="folder holding generated/ and real/ (default: data/external)")
    source = parser.parse_args().source
    scores = {c["clip"]: c for c in json.loads(REPORT.read_text())["clips"]}

    def find(kind: str, stem: str) -> Path:
        # The NFI's files are named like Sora_7.mp4, Pexels' like 4494788-hd_1920_1080_30fps.mp4.
        number = lambda p: p.stem.split("-")[0].split("_")[0]
        hits = [p for p in (source / kind).glob("*.mp4")
                if (p.stem if kind == "generated" else number(p)) == stem]
        if len(hits) != 1:
            raise SystemExit(f"expected one {kind} clip for {stem}, found {len(hits)}")
        return hits[0]

    CLIPS.mkdir(parents=True, exist_ok=True)
    entries = []
    for kind, stems in (("generated", GENERATED), ("real", REAL)):
        for stem in stems:
            path = find(kind, stem)
            scored = scores[path.name]
            if kind == "generated":
                generator = GENERATORS[stem.split("_")[0]]
                name, truth = f"ai-{generator.lower()}-{stem.split('_')[1]}.mp4", "ai"
            else:
                generator, name, truth = None, f"real-{stem}.mp4", "real"
            cut(path, CLIPS / name)
            entries.append({"src": f"clips/{name}", "truth": truth, "generator": generator, "credit": CREDIT[truth],
                            "detector": round(scored["score_rhythm"], 3)})
            print(f"  {name:22s} rhythm {scored['score_rhythm']:.2f}")

    kept = {Path(e["src"]).name for e in entries}
    for old in sorted(CLIPS.glob("*.mp4")):
        if old.name not in kept:
            old.unlink()
            print(f"  removed {old.name} (an earlier pick)")
    GAME.write_text("[\n" + ",\n".join(f"  {json.dumps(e)}" for e in entries) + "\n]\n")
    right = sum((e["detector"] >= 0.5) == (e["truth"] == "ai") for e in entries)
    print(f"Saved {len(entries)} clips and {GAME.relative_to(ROOT)}. The rhythm detector gets {right} of them right.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
