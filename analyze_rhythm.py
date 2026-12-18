"""Q5 development analysis (train and val): the decoder rhythm.

    python analyze_rhythm.py

Reads the series that extract_rhythm.py packed (results/part2/rhythm_train_val.npz)
and the Q1-Q3 measures that analyze_part2.py saved (results/part2/measures_dev.csv),
then runs the protocol's Q5 analyses on train and val:

- paired comparisons of the four rhythm measures for each generator and mode,
  for the clips as they are and under each control: frames shuffled, both
  clips re-encoded, frame types accounted for, real frames averaged instead
  of dropped, and each measure adjusted for face size
- separation on val, with the direction taken from train
- the rhythm and face + rhythm detectors, next to the face, format-only and
  CLIP ones, on the generators they were trained on and with each one left out
- exploratory: the 24-frame rhythm, the average shape of the beat, and how
  often the files' frame types follow the decoder's groups

Nothing here reads the test split. Results go to results/part2/rhythm_dev_report.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

import analyze_part2
from evaluate import benjamini_hochberg
from make_part2_splits import CLIP_LIST, HELD_OUT
from rppg.rhythm import adjusted_score, codec_classes, scores

RESULTS = analyze_part2.RESULTS
PRIMARY = ["sharp4", "change4", "sharp8", "change8"]
EXPLORATORY = ["sharp24", "change24"]
# Each comparison: generated and real columns (prefixes of the measure names), and whether
# the test runs on logs. The frame-type-adjusted measures are gaps between logs already.
COMPARISONS = {"as is": ("", "real_", True),
               "frames shuffled": ("shuffled_", "real_shuffled_", True),
               "both re-encoded": ("reencoded_", "real_reencoded_", True),
               "frame types accounted for": ("adjusted_", "real_adjusted_", False),
               "real frames averaged": ("", "averaged_real_", True)}
MIN_PAIRS = 10


def load_series(path: Path) -> dict[str, dict]:
    """kind/name/series keys of the pack, grouped by clip."""
    clips: dict[str, dict] = {}
    with np.load(path) as z:
        for key in z.files:
            if key.count("/") == 2:
                kind, name, series = key.split("/")
                clips.setdefault(name, {"kind": kind})[series] = z[key]
    return clips


def on_cycle(types: str, period: int = 4) -> float:
    """Share of frames after the first whose type matches B B B P repeating from frame 1,
    the pattern that lines up exactly with a decoder that groups 4 frames after the first."""
    expected = ["P" if i % period == 0 else "B" for i in range(1, len(types))]
    return float(np.mean([t == e for t, e in zip(types[1:], expected)])) if len(types) > 1 else float("nan")


def clip_row(name: str, s: dict) -> dict:
    step, n = int(s["step"]), int(s["n_frames"])
    row = {"name": name, "kind": s["kind"], "step": step, "average": bool(s["average"]),
           "fps": float(s["fps"]), "n_frames": n, **scores(s["sharpness"], s["change"])}
    for variant in ("shuffled", "reencoded"):
        if f"{variant}_sharpness" in s:
            row.update({f"{variant}_{k}": v
                        for k, v in scores(s[f"{variant}_sharpness"], s[f"{variant}_change"], (4, 8)).items()})
    if "types" in s:
        # Runs of B-frames have to be read at the file's own rate, before any frames were dropped.
        classes = codec_classes(str(s.get("source_types", s["types"])))[::step][:n]
        for period in (4, 8):
            row[f"adjusted_sharp{period}"] = adjusted_score(s["sharpness"], [classes], period)
            row[f"adjusted_change{period}"] = adjusted_score(s["change"], [classes[1:], classes[:-1]], period)
        row["on_cycle"] = on_cycle(str(s["types"]))
        row["b_frames"] = str(s["types"]).count("B") / n
    return row


def pair_table(clips: pd.DataFrame) -> pd.DataFrame:
    """Each train or val generated clip with its source real at the matched rate,
    frames dropped (real_) and averaged (averaged_real_)."""
    with CLIP_LIST.open(newline="") as f:
        pairs = pd.DataFrame([r for r in csv.DictReader(f) if r["split"] in ("train", "val")])
    pairs = pairs.rename(columns={"real_fps": "source_fps"})
    pairs["name"] = pairs["clip"].map(lambda p: Path(p).stem)
    pairs["real_step"] = pairs["real_step"].astype(int)
    pairs["real_name"] = pairs["source"] + "__step" + pairs["real_step"].astype(str)
    pairs["averaged_name"] = np.where(pairs["real_step"] > 1, pairs["real_name"] + "_avg", pairs["real_name"])
    by_name = clips.set_index("name").drop(columns=["kind"])
    out = pairs.join(by_name, on="name", how="inner")
    out = out.join(by_name.drop(columns=["step"]).add_prefix("real_"), on="real_name", how="inner")
    return out.join(by_name[PRIMARY].add_prefix("averaged_real_"), on="averaged_name")


def paired_tests(p: pd.DataFrame, gen: str, real: str, measures: list, log: bool = True) -> list:
    """Wilcoxon signed-rank on each measure (its log, by default), generated against its own
    source real, per generator and mode, with Benjamini-Hochberg over the whole family."""
    rows = []
    for (mode, generator), d in p.groupby(["mode", "generator"]):
        for m in measures:
            if gen + m not in d or real + m not in d:
                continue
            g, r = (np.log(d[gen + m]), np.log(d[real + m])) if log else (d[gen + m], d[real + m])
            diff = (g - r).replace([np.inf, -np.inf], np.nan).dropna()
            if len(diff) < MIN_PAIRS:
                continue
            stat = wilcoxon(diff) if (diff != 0).any() else None
            rows.append({"measure": m, "mode": mode, "generator": generator, "n": int(len(diff)),
                         "median_log_change": float(diff.median()), "share_higher": float((diff > 0).mean()),
                         "p": float(stat.pvalue) if stat else 1.0})
    for row, q in zip(rows, benjamini_hochberg(np.array([r["p"] for r in rows])) if rows else []):
        row["q"] = float(q)
    return rows


def separation(p: pd.DataFrame, gen: str, real: str, measures: list) -> list:
    """Val AUC of each measure, with the direction seen on train."""
    rows = []
    for (mode, generator), d in p.groupby(["mode", "generator"]):
        tr, va = d[d["split"] == "train"], d[d["split"] == "val"]
        for m in measures:
            if gen + m not in d or real + m not in d:
                continue
            sign = np.sign(np.nanmedian(tr[gen + m]) - np.nanmedian(tr[real + m]))
            sign = sign if np.isfinite(sign) and sign != 0 else 1.0
            pos = va[gen + m].dropna()
            neg = va.drop_duplicates("real_name")[real + m].dropna()
            if len(pos) >= MIN_PAIRS and len(neg) >= MIN_PAIRS:
                y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
                rows.append({"measure": m, "mode": mode, "generator": generator,
                             "auc": float(roc_auc_score(y, sign * np.r_[pos, neg]))})
    return rows


def beat_shape(p: pd.DataFrame, clips: dict, period: int = 4) -> dict:
    """Average position profile of sharpness and change over a cycle, relative to each
    clip's mean, for the generated clips of each generator and their paired reals."""
    out = {}
    for generator, d in p.groupby("generator"):
        for kind, names in (("generated", d["name"]), ("real", d["real_name"].drop_duplicates())):
            for series in ("sharpness", "change"):
                profiles = []
                for name in names:
                    x = np.asarray(clips[name][series], dtype=float)
                    cycles = len(x) // period
                    if cycles >= 2 and x.mean() > 0:
                        profiles.append(x[:cycles * period].reshape(cycles, period).mean(axis=0) / x.mean() - 1)
                if profiles:
                    out.setdefault(generator, {})[f"{kind} {series}"] = np.mean(profiles, axis=0).round(4).tolist()
    return out


def face_size_tests(p: pd.DataFrame, sizes: pd.Series, measures: list) -> tuple[dict, list]:
    """The main paired comparison with each log measure's face-size trend removed, the slope
    fitted on plain real train clips (protocol, More checks). Clips without a face are left out."""
    q = p.assign(size=np.log(p["name"].map(sizes)), real_size=np.log(p["real_name"].map(sizes)))
    fit = q[q["split"] == "train"].drop_duplicates("real_name")
    slopes = {}
    for m in measures:
        y, x = np.log(fit[f"real_{m}"]), fit["real_size"]
        ok = np.isfinite(y) & np.isfinite(x)
        slopes[m] = float(np.polyfit(x[ok], y[ok], 1)[0])
        q[m] = q[m] * np.exp(-slopes[m] * q["size"])
        q[f"real_{m}"] = q[f"real_{m}"] * np.exp(-slopes[m] * q["real_size"])
    return slopes, paired_tests(q, "", "real_", measures)


def with_face_measures(p: pd.DataFrame, measures: pd.DataFrame) -> pd.DataFrame:
    """The Q1-Q3 pairs table of analyze_part2, with the rhythm measures added on both sides."""
    gen, real = analyze_part2.tables(measures)
    analyze_part2.add_q1_and_signature(gen, real)
    face = analyze_part2.pairs(gen, real)
    rhythm = p.set_index("name")[PRIMARY + [f"real_{m}" for m in PRIMARY]]
    return face.join(rhythm, on="name", how="inner")


def main() -> None:
    parser = argparse.ArgumentParser(description="Q5 development analysis (train and val).")
    parser.add_argument("--pack", type=Path, default=RESULTS / "rhythm_train_val.npz")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--shuffles", type=int, default=10)
    args = parser.parse_args()

    clips = load_series(args.pack)
    table = pd.DataFrame([clip_row(name, s) for name, s in clips.items()])
    p = pair_table(table)
    p = p[~p["generator"].isin(HELD_OUT)]
    report = {"n_pairs": int(len(p)), "n_real_clips": int(p["real_name"].nunique()),
              "short_clips": int((p["n_frames"] < (4 * p["fps"] + 1e-9).astype(int)).sum())}

    report["paired"] = {label: paired_tests(p, gen, real, PRIMARY, log)
                        for label, (gen, real, log) in COMPARISONS.items()}
    report["separation_val"] = {label: separation(p, gen, real, PRIMARY)
                                for label, (gen, real, _) in COMPARISONS.items()}
    report["exploratory_24"] = paired_tests(p[p["fps"] > 20], "", "real_", EXPLORATORY)
    report["beat_shape_4"] = beat_shape(p, clips, 4)
    report["beat_shape_8"] = beat_shape(p, clips, 8)
    report["frame_types"] = {
        "on_cycle": {**{g: float(d["on_cycle"].median()) for g, d in p.groupby("generator")},
                     "real": float(p.drop_duplicates("real_name")["real_on_cycle"].median())},
        "informative_share": {g: float(d["adjusted_sharp4"].notna().mean()) for g, d in p.groupby("generator")},
    }

    measures = analyze_part2.load_measures(Path("cache/part2"), RESULTS / "measures_dev.csv", args.workers)
    slopes, sized = face_size_tests(p, measures.set_index("name")["face_pixels"], PRIMARY)
    report["face_size_slopes"], report["paired_face_size"] = slopes, sized

    face = with_face_measures(p, measures)
    sets = {"rhythm": PRIMARY,
            "face + rhythm": analyze_part2.DETECTORS["face"] + PRIMARY,
            "face": analyze_part2.DETECTORS["face"],
            "format": analyze_part2.FORMAT}
    models = {}
    if analyze_part2.CLIP_PACK.exists():
        face, sets["clip"] = analyze_part2.with_clip(face)
        models["clip"] = analyze_part2.clip_model
    report["n_pairs_detectors"] = int(len(face))
    report["detectors"] = analyze_part2.detectors(face, sets, args.shuffles, models)

    out = RESULTS / "rhythm_dev_report.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
