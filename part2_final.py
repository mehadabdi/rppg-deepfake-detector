"""Part 2's final test: freeze everything fitted on train, then score the test set once.

    python part2_final.py freeze                    # fit on train; writes frozen/part2.json and models/part2/
    python part2_final.py score                     # after the part2-frozen tag: test, held-out, DFD
    python part2_final.py score --compression c40   # the CRF 40 rerun, with nothing refitted
    python part2_final.py freeze --dry-run          # the same code with val standing in for test,
    python part2_final.py score --dry-run           # to try it before anything is frozen

The freeze fits on the train split of the six development generators only: the
Q1 thresholds, the RGB signature, the face-size slopes, the direction of every
measure, and the six detectors (face, background, format only, CLIP, rhythm and
face + rhythm). Scoring reads only what the freeze saved, checks each model's
fingerprint first, and fits nothing, except the shuffled-label control, which by
definition retrains on shuffled train labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import mannwhitneyu, rankdata

import analyze_part2 as dev
import analyze_rhythm as q5
import extract_part2
from evaluate import benjamini_hochberg, make_model
from make_part2_splits import CLIP_LIST, GENERATOR_FPS, HELD_OUT, REAL_VIDEOS, rate_step

CLIP = [f"clip_{i}" for i in range(512)]
Q123 = [m for names in dev.QUESTIONS.values() for m in names]
Q123_COLUMNS = [f"{s}_{m}" for s in dev.SETS for m in Q123]
Q5_PREFIXES = {"as is": "", "frames shuffled": "shuffled_", "both re-encoded": "reencoded_",
               "frame types accounted for": "adjusted_"}
Q5_COLUMNS = [p + m for p in Q5_PREFIXES.values() for m in q5.PRIMARY] + q5.EXPLORATORY
DETECTORS = {"face": dev.DETECTORS["face"],
             "background": dev.DETECTORS["background"],
             "format": dev.FORMAT,
             "clip": CLIP,
             "rhythm": q5.PRIMARY,
             "face + rhythm": dev.DETECTORS["face"] + q5.PRIMARY}
SHUFFLES, RESAMPLES, MIN_CLIPS = 10, 2000, 10


def paths(dry_run: bool) -> tuple[Path, Path]:
    """The frozen manifest and model folder (a dry run keeps its own, never committed)."""
    return (Path("frozen/part2_dry_run.json"), Path("models/part2_dry_run")) if dry_run else \
        (Path("frozen/part2.json"), Path("models/part2"))


def unit(source: str) -> str:
    """The bootstrap unit: the source video, or for DFD (named actor__scene) the actor."""
    return source.split("__")[0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- tables

def clip_table(splits: list[str], compression: str, workers: int) -> pd.DataFrame:
    """Every extracted clip of these splits, one row each: Q1-Q3 measures and format
    variables, Q5 rhythm scores, and the CLIP embedding."""
    cache, results = extract_part2.folders(compression)
    stem = "_".join(splits)
    names = {job["name"] for job in extract_part2.plan(splits, compression)}
    measures = dev.load_measures(cache, results / ("measures_dev.csv" if stem == "train_val" else f"measures_{stem}.csv"),
                                 workers, names)
    table = measures.set_index("name")
    rows = [q5.clip_row(name, s) for name, s in q5.load_series(results / f"rhythm_{stem}.npz").items()]
    rhythm = pd.DataFrame(rows).set_index("name").drop(columns=["kind", "step", "average", "fps"])
    with np.load(results / f"clip_{stem}.npz") as z:
        embeddings = pd.DataFrame(z["embedding"], index=z["name"], columns=CLIP)
    table = table.join(rhythm.rename(columns={"n_frames": "rhythm_frames"}), how="outer").join(embeddings)
    table.index.name = "name"
    return table[table.index.isin(names)]


def gen_real(table: pd.DataFrame, splits: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generated clips with their clip-list rows (matched or not), and every real clip version."""
    with CLIP_LIST.open(newline="") as f:
        clips = pd.DataFrame([r for r in csv.DictReader(f) if r["split"] in splits])
    clips["name"] = clips["clip"].map(lambda p: Path(p).stem)
    clips["real_step"] = pd.to_numeric(clips["real_step"]).astype("Int64")
    clips["source_fps"] = clips.pop("real_fps").astype(float)
    gen = clips.join(table, on="name", how="inner")

    split_of = clips.drop_duplicates("source").set_index("source")["split"]
    real = table[table.index.str.contains("__step")].copy()
    real["source"] = real.index.str.split("__step").str[0]
    real["step"] = real.index.str.extract(r"__step(\d+)", expand=False).astype(int).to_numpy()
    real["average"] = real.index.str.endswith("_avg")
    real["split"] = real["source"].map(split_of)
    return gen, real[real["split"].notna()].reset_index()


def pairs(gen: pd.DataFrame, real: pd.DataFrame, average: bool = False) -> pd.DataFrame:
    """Each generated clip that has a frame-rate-matched source, with that real clip (real_ columns)."""
    matched = gen[gen["real_step"].notna()].astype({"real_step": int})
    return dev.pairs(matched, real, average)


# ---------------------------------------------------------------- freeze

def fit_q1_signature(real_train: pd.DataFrame) -> dict:
    """Q1 thresholds per frame-rate group and the RGB signature, from plain real train clips."""
    plain = real_train[~real_train["average"]]
    thresholds = {int(g): float(np.nanpercentile(d["face_snr"], dev.Q1_PERCENTILE))
                  for g, d in plain.groupby("rate_group")}
    passing = plain[plain["face_snr"] >= plain["rate_group"].map(thresholds)]
    ref = passing[["face_rgb_rg", "face_rgb_bg"]].dropna().to_numpy()
    return {"q1_thresholds_db": thresholds, "rgb_mean": ref.mean(axis=0).tolist(),
            "rgb_cov": np.cov(ref.T).tolist(), "rgb_clips": len(ref)}


def apply_q1_signature(df: pd.DataFrame, fitted: dict) -> None:
    thresholds = {int(g): t for g, t in fitted["q1_thresholds_db"].items()}
    df["q1_pass"] = df["face_snr"] >= df["rate_group"].map(thresholds)
    mean, inv = np.array(fitted["rgb_mean"]), np.linalg.inv(np.array(fitted["rgb_cov"]))
    for s in dev.SETS:
        d = df[[f"{s}_rgb_rg", f"{s}_rgb_bg"]].to_numpy() - mean
        df[f"{s}_rgb_dist"] = np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))


def _sign(d: pd.DataFrame, col: str) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s = np.sign(np.nanmedian(d[col]) - np.nanmedian(d[f"real_{col}"]))
    return float(s) if np.isfinite(s) and s != 0 else 1.0


def fit_directions(p_train: pd.DataFrame) -> dict:
    """+1 where generated clips are higher on train, -1 where lower: per combination and pooled
    (the pooled one serves the held-out generators, which have no train clips)."""
    columns = [c for c in Q123_COLUMNS + Q5_COLUMNS if c in p_train and f"real_{c}" in p_train]
    by_combination = {f"{mode}|{generator}|{col}": _sign(d, col)
                      for (mode, generator), d in p_train.groupby(["mode", "generator"]) for col in columns}
    return {"pooled": {col: _sign(p_train, col) for col in columns}, "by_combination": by_combination}


def fit_q5_face_size(real_train: pd.DataFrame) -> dict:
    """Slope of each log rhythm score on log face size, from plain real train clips."""
    plain = real_train[~real_train["average"]]
    size, slopes = np.log(plain["face_pixels"]), {}
    for m in q5.PRIMARY:
        score = np.log(plain[m])
        ok = np.isfinite(size) & np.isfinite(score)
        slopes[m] = float(np.polyfit(size[ok], score[ok], 1)[0])
    return slopes


def train_detectors(p_train: pd.DataFrame, folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, cols in DETECTORS.items():
        x, y, _ = dev._xy(p_train, cols)
        model = (dev.clip_model if name == "clip" else make_model)().fit(x, y)
        path = folder / f"{name.replace(' + ', '_')}.joblib"
        joblib.dump(model, path, compress=3)
        out[name] = {"features": cols, "model": str(path), "sha256": sha256(path),
                     "training_data_sha256": hashlib.sha256(np.ascontiguousarray(x).tobytes() + y.tobytes()).hexdigest(),
                     "generated": int(y.sum()), "real": int((1 - y).sum())}
    return out


def freeze(args) -> int:
    manifest_path, model_folder = paths(args.dry_run)
    if manifest_path.exists() and not args.dry_run:
        print(f"{manifest_path} already exists. The freeze happens once; delete it only if nothing was scored.")
        return 1
    gen, real = gen_real(clip_table(["train", "val"], "c23", args.workers), ["train"])
    gen = gen[~gen["generator"].isin(HELD_OUT)]
    fitted = fit_q1_signature(real)
    for df in (gen, real):
        apply_q1_signature(df, fitted)
    p_train = pairs(gen, real)
    manifest = {
        "frozen": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "dry_run": args.dry_run,
        "train": {"pairs": len(p_train), "real_clips": int(p_train["real_name"].nunique()),
                  "generators": sorted(p_train["generator"].unique())},
        **fitted,
        "face_size_slopes": {"q1_q3": dev.face_size_fits(real, [f"face_{m}" for m in Q123]),
                             "q5_log": fit_q5_face_size(real)},
        "directions": fit_directions(p_train),
        "detectors": train_detectors(p_train, model_folder),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "opencv": cv2.__version__},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"Froze {len(manifest['detectors'])} detectors trained on {len(p_train)} train pairs: {manifest_path}")
    return 0


# ---------------------------------------------------------------- scoring helpers

def auc(y: np.ndarray, score: np.ndarray) -> float:
    """ROC AUC through ranks (the Mann-Whitney U statistic), fast enough to bootstrap."""
    ranks = rankdata(score)
    pos = y == 1
    n1, n0 = pos.sum(), len(y) - pos.sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def bootstrap(parts: list[tuple], statistic, n: int = RESAMPLES, seed: int = 0) -> list[float]:
    """95% interval of statistic(resampled parts), resampling units (shared across parts).
    Each part is (y, score, units); statistic gets the list of resampled (y, score) pairs."""
    rng = np.random.default_rng(seed)
    ids = np.unique(np.concatenate([u for _, _, u in parts]))
    where = [{i: np.flatnonzero(u == i) for i in np.unique(u)} for _, _, u in parts]
    values = []
    for _ in range(n):
        draw = rng.choice(ids, len(ids))
        resampled = []
        for (y, s, _), index in zip(parts, where):
            take = np.concatenate([index[i] for i in draw if i in index] or [np.empty(0, int)])
            resampled.append((y[take], s[take]))
        value = statistic(resampled)
        if np.isfinite(value):
            values.append(value)
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if values else [np.nan, np.nan]


def mean_auc(resampled) -> float:
    aucs = [auc(y, s) for y, s in resampled if len(np.unique(y)) == 2]
    return float(np.mean(aucs)) if aucs else float("nan")


def xy_units(p: pd.DataFrame, cols: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, sources = dev._xy(p, cols)
    return x, y, np.array([unit(s) for s in sources])


def load_models(manifest: dict) -> dict:
    models = {}
    for name, entry in manifest["detectors"].items():
        path = Path(entry["model"])
        if sha256(path) != entry["sha256"]:
            raise RuntimeError(f"{path} changed since the freeze")
        models[name] = joblib.load(path)
    return models


# ---------------------------------------------------------------- scoring

def detector_scores(models: dict, groups: dict, real_sets: dict) -> dict:
    """Every frozen detector on every group: AUC per combination and their mean with a 95%
    interval, balanced accuracy at 0.5, and the share of each real set flagged as generated."""
    out = {}
    for name, model in models.items():
        cols, res = DETECTORS[name], {}
        for group, p in groups.items():
            combos, parts = [], []
            for (mode, generator), d in p.groupby(["mode", "generator"]):
                x, y, units = xy_units(d, cols)
                score = model.predict_proba(x)[:, 1]
                parts.append((y, score, units))
                combos.append({"mode": mode, "generator": generator, "auc": auc(y, score),
                               "auc_95": bootstrap([(y, score, units)], mean_auc),
                               "balanced_accuracy": float(np.mean([(score[y == 1] >= 0.5).mean(),
                                                                   (score[y == 0] < 0.5).mean()])),
                               "n_generated": int(y.sum()), "n_real": int((1 - y).sum())})
            if combos:
                res[group] = {"mean_auc": float(np.mean([c["auc"] for c in combos])),
                              "mean_auc_95": bootstrap(parts, mean_auc),
                              "mean_balanced_accuracy": float(np.mean([c["balanced_accuracy"] for c in combos])),
                              "combinations": combos}
        for label, real in real_sets.items():
            score = model.predict_proba(real[cols].to_numpy(float))[:, 1]
            units = real["name"].map(lambda n: unit(n.split("__step")[0])).to_numpy()
            flagged = (score >= 0.5).astype(float)
            res[label] = {"share_flagged": float(flagged.mean()), "n": len(flagged),
                          "share_95": bootstrap([(flagged, flagged, units)], lambda r: float(np.mean(r[0][0])))}
        out[name] = res
    return out


def shuffled_labels(p_train: pd.DataFrame, p_test: pd.DataFrame, n: int = SHUFFLES) -> dict:
    """Each detector retrained n times on shuffled train labels; mean test AUC over combinations."""
    out = {}
    for name, cols in DETECTORS.items():
        x, y, _ = dev._xy(p_train, cols)
        rng, means = np.random.default_rng(0), []
        for _ in range(n):
            model = (dev.clip_model if name == "clip" else make_model)().fit(x, rng.permutation(y))
            aucs = []
            for _, d in p_test.groupby(["mode", "generator"]):
                xt, yt, _ = dev._xy(d, cols)
                aucs.append(auc(yt, model.predict_proba(xt)[:, 1]))
            means.append(float(np.mean(aucs)))
        out[name] = {"mean_auc": float(np.mean(means)), "aucs": means,
                     "within_0.45_0.55": bool(0.45 <= np.mean(means) <= 0.55)}
    return out


def separation(p: pd.DataFrame, columns: list, directions: dict) -> list:
    """Single-measure AUC of generated against real clips (each real clip once), the direction
    frozen from train: per combination, or pooled for generators without train clips."""
    rows = []
    for (mode, generator), d in p.groupby(["mode", "generator"]):
        reals = d.drop_duplicates("real_name")
        for col in columns:
            if col not in d or f"real_{col}" not in d:
                continue
            sign = directions["by_combination"].get(f"{mode}|{generator}|{col}", directions["pooled"].get(col, 1.0))
            pos, neg = d[col].dropna().to_numpy(), reals[f"real_{col}"].dropna().to_numpy()
            if len(pos) >= MIN_CLIPS and len(neg) >= MIN_CLIPS:
                rows.append({"mode": mode, "generator": generator, "measure": col,
                             "auc": auc(np.r_[np.ones(len(pos)), np.zeros(len(neg))], sign * np.r_[pos, neg])})
    return rows


def face_specific(p: pd.DataFrame, directions: dict) -> list:
    """Face separation minus background separation with a 95% interval over source videos; a face
    result counts as face-specific only if the whole interval is above zero."""
    rows = []
    for (mode, generator), d in p.groupby(["mode", "generator"]):
        reals = d.drop_duplicates("real_name")
        for m in Q123:
            if f"background_{m}" not in d:   # face / background flicker has no background version
                continue
            parts = []
            for s in ("face", "background"):
                col = f"{s}_{m}"
                sign = directions["by_combination"].get(f"{mode}|{generator}|{col}", directions["pooled"].get(col, 1.0))
                gen_ok, real_ok = d[col].notna(), reals[f"real_{col}"].notna()
                y = np.r_[np.ones(gen_ok.sum()), np.zeros(real_ok.sum())]
                score = sign * np.r_[d.loc[gen_ok, col], reals.loc[real_ok, f"real_{col}"]]
                units = np.r_[d.loc[gen_ok, "source"], reals.loc[real_ok, "source"]].astype(str)
                parts.append((y, score, units))
            if min(min(part[0].sum(), (1 - part[0]).sum()) for part in parts) < MIN_CLIPS:
                continue
            gap = auc(*parts[0][:2]) - auc(*parts[1][:2])
            interval = bootstrap(parts, lambda r: auc(*r[0]) - auc(*r[1]))
            rows.append({"mode": mode, "generator": generator, "measure": m, "face_minus_background": gap,
                         "interval_95": interval, "face_specific": bool(interval[0] > 0)})
    return rows


def real_vs_real(ffpp: pd.DataFrame, dfd: pd.DataFrame, models: dict, columns: list) -> dict:
    """FF++ test reals against DFD reals within each frame-rate group: orientation-free AUC of
    every measure and every frozen detector's score (0.5 means the source dataset can't be told)."""
    out = {"measures": [], "detectors": []}
    for group in sorted(set(ffpp["rate_group"]) & set(dfd["rate_group"])):
        a, b = ffpp[ffpp["rate_group"] == group], dfd[dfd["rate_group"] == group]
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        for col in columns:
            values = np.r_[a[col], b[col]].astype(float)
            ok = np.isfinite(values)
            if ok[:len(a)].sum() >= MIN_CLIPS and ok[len(a):].sum() >= MIN_CLIPS:
                value = auc(y[ok], values[ok])
                out["measures"].append({"rate_group": int(group), "measure": col, "auc": max(value, 1 - value)})
        for name, model in models.items():
            score = model.predict_proba(np.r_[a[DETECTORS[name]], b[DETECTORS[name]]].astype(float))[:, 1]
            value = auc(y, score)
            out["detectors"].append({"rate_group": int(group), "detector": name, "auc": max(value, 1 - value),
                                     "n_ffpp": len(a), "n_dfd": len(b)})
    return out


def q5_size_adjusted(p: pd.DataFrame, slopes: dict) -> pd.DataFrame:
    q = p.copy()
    for m, slope in slopes.items():
        q[m] = q[m] * np.exp(-slope * np.log(q["face_pixels"]))
        q[f"real_{m}"] = q[f"real_{m}"] * np.exp(-slope * np.log(q["real_face_pixels"]))
    return q


def paired(p: pd.DataFrame, p_averaged: pd.DataFrame, gen: pd.DataFrame, real: pd.DataFrame, frozen: dict) -> dict:
    """Paired tests for Q1-Q3 and Q5 with all their versions (Benjamini-Hochberg within each question)."""
    slopes = frozen["face_size_slopes"]
    everyone = p.assign(q1_pass=True, real_q1_pass=True)
    sized = pairs(dev.size_adjusted(gen, slopes["q1_q3"]), dev.size_adjusted(real, slopes["q1_q3"]))
    out = {"Q1-Q3": {"as is": dev.paired_tests(p), "real frames averaged": dev.paired_tests(p_averaged),
                     "face size": dev.paired_tests(sized),
                     "Q2 on all clips": [r for r in dev.paired_tests(everyone) if r["question"] == "Q2"]}}
    out["Q5"] = {label: q5.paired_tests(p, prefix, f"real_{prefix}", q5.PRIMARY, prefix != "adjusted_")
                 for label, prefix in Q5_PREFIXES.items()}
    out["Q5"]["real frames averaged"] = q5.paired_tests(p_averaged, "", "real_", q5.PRIMARY)
    out["Q5"]["face size"] = q5.paired_tests(q5_size_adjusted(p, slopes["q5_log"]), "", "real_", q5.PRIMARY)
    out["Q5"]["exploratory, period 24"] = q5.paired_tests(p, "", "real_", q5.EXPLORATORY)
    return out


def matching(gen: pd.DataFrame, real: pd.DataFrame) -> dict:
    """What the frame-rate matching drops: kept and dropped pairs per combination, the source frame
    rates dropped, and kept against dropped source videos on resolution, face size, brightness, bitrate."""
    plain = real[~real["average"]].sort_values("step").drop_duplicates("source").set_index("source")
    videos = {}
    for source in plain.index:
        cap = cv2.VideoCapture(str(REAL_VIDEOS["ffpp"] / f"{source}.mp4"))
        frames, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        size = (REAL_VIDEOS["ffpp"] / f"{source}.mp4").stat().st_size
        videos[source] = {"resolution": float(plain.at[source, "width"] * plain.at[source, "height"]),
                          "face_pixels": float(plain.at[source, "face_pixels"]),
                          "brightness": float(plain.at[source, "brightness"]),
                          "bitrate": 8 * size / (frames / fps) if frames and fps else np.nan}
    videos = pd.DataFrame(videos).T
    rows = []
    for (mode, generator), d in gen.groupby(["mode", "generator"]):
        kept, dropped = d[d["real_step"].notna()], d[d["real_step"].isna()]
        row = {"mode": mode, "generator": generator, "kept": len(kept), "dropped": len(dropped),
               "dropped_source_fps": sorted({round(f, 2) for f in dropped["source_fps"]})}
        for var in videos.columns:
            a = videos[var].reindex(kept["source"]).dropna()
            b = videos[var].reindex(dropped["source"]).dropna()
            if len(a) >= 5 and len(b) >= 5:
                row[var] = {"kept_median": float(a.median()), "dropped_median": float(b.median()),
                            "p": float(mannwhitneyu(a, b).pvalue)}
        rows.append(row)
    return {"combinations": rows}


def unpaired(gen: pd.DataFrame, real: pd.DataFrame, models: dict, directions: dict) -> list:
    """Each combination on all its clips, matched or not, against every real clip at its frame
    rate: Mann-Whitney U and AUC per measure, and each detector's AUC."""
    plain = real[~real["average"]].set_index("name")
    sources = gen.drop_duplicates("source").set_index("source")["source_fps"]
    rows = []
    for (mode, generator), d in gen.groupby(["mode", "generator"]):
        steps = {s: rate_step(fps, GENERATOR_FPS[generator]) for s, fps in sources.items()}
        names = [f"{s}__step{k}" for s, k in steps.items() if k is not None]
        r = plain.reindex([n for n in names if n in plain.index])
        row = {"mode": mode, "generator": generator, "n_generated": len(d), "n_real": len(r), "measures": {}}
        for col in [f"face_{m}" for m in Q123] + q5.PRIMARY:
            a, b = d[col].dropna(), r[col].dropna()
            if len(a) >= MIN_CLIPS and len(b) >= MIN_CLIPS:
                sign = directions["by_combination"].get(f"{mode}|{generator}|{col}", directions["pooled"].get(col, 1.0))
                row["measures"][col] = {"auc": auc(np.r_[np.ones(len(a)), np.zeros(len(b))], sign * np.r_[a, b]),
                                        "p": float(mannwhitneyu(a, b).pvalue)}
        y = np.r_[np.ones(len(d)), np.zeros(len(r))]
        row["detectors"] = {name: auc(y, model.predict_proba(np.r_[d[DETECTORS[name]], r[DETECTORS[name]]]
                                                             .astype(float))[:, 1])
                            for name, model in models.items()}
        rows.append(row)
    ps = [m["p"] for row in rows for m in row["measures"].values()]
    for (row, col), q in zip([(row, col) for row in rows for col in row["measures"]], benjamini_hochberg(np.array(ps))):
        row["measures"][col]["q"] = float(q)
    return rows


def score(args) -> int:
    manifest_path, _ = paths(args.dry_run)
    if not manifest_path.exists():
        print(f"Nothing is frozen yet: run `python part2_final.py freeze{' --dry-run' if args.dry_run else ''}` first.")
        return 1
    frozen = json.loads(manifest_path.read_text())
    try:
        models = load_models(frozen)
    except (OSError, RuntimeError) as err:
        print(f"Can't score: {err}.")
        return 1

    splits = ["val"] if args.dry_run else ["test"] if args.compression == "c40" else ["test", "dfd"]
    train_table = clip_table(["train", "val"], "c23", args.workers)
    table = train_table if args.dry_run else clip_table(splits, args.compression, args.workers)
    gen, real = gen_real(table, splits)
    train_gen, train_real = gen_real(train_table, ["train"])
    for df in (gen, real, train_gen, train_real):
        apply_q1_signature(df, frozen)
    p_train = pairs(train_gen[~train_gen["generator"].isin(HELD_OUT)], train_real)

    test = "val" if args.dry_run else "test"
    p, p_averaged = pairs(gen, real), pairs(gen, real, average=True)
    p_test, avg_test = p[p["split"] == test], p_averaged[p_averaged["split"] == test]
    groups = {"development generators": p_test[~p_test["generator"].isin(HELD_OUT)],
              "held-out generators": p_test[p_test["generator"].isin(HELD_OUT)],
              "DFD": p[p["split"] == "dfd"]}
    groups = {k: v for k, v in groups.items() if len(v)}
    reals = {"DFD reals flagged": groups["DFD"].drop_duplicates("real_name").pipe(
        lambda d: d[[c for c in d if c.startswith("real_")]].rename(columns=lambda c: c[5:]))} if "DFD" in groups else {}

    real_test = real[(real["split"] == test) & ~real["average"]]
    report = {"frozen": {k: frozen[k] for k in ("frozen", "dry_run", "train", "versions")},
              "scored": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "compression": args.compression,
              "n": {g: {"pairs": len(d), "real_clips": int(d["real_name"].nunique())} for g, d in groups.items()},
              "q1_pass_rates": {
                  "real": {str(g): float(d["q1_pass"].mean()) for g, d in real_test[real_test["face_snr"].notna()]
                           .groupby("rate_group")},
                  "generated": {f"{m} {g}": float(d["q1_pass"].mean()) for (m, g), d in
                                gen[(gen["split"] == test) & gen["face_snr"].notna()].groupby(["mode", "generator"])}},
              "paired": paired(p_test, avg_test, gen[gen["split"] == test], real, frozen),
              "separation": {"Q1-Q3": separation(p_test, Q123_COLUMNS, frozen["directions"]),
                             "Q5": separation(p_test, Q5_COLUMNS, frozen["directions"])},
              "face_specific": face_specific(p_test, frozen["directions"]),
              "detectors": detector_scores(models, groups, reals),
              "shuffled_labels": shuffled_labels(p_train, groups["development generators"])}
    if "DFD" in groups:
        report["paired_dfd"] = paired(groups["DFD"], p_averaged[p_averaged["split"] == "dfd"],
                                      gen[gen["split"] == "dfd"], real, frozen)
        ffpp_reals = p_test.drop_duplicates("real_name")
        report["real_vs_real"] = real_vs_real(
            real.set_index("name").loc[ffpp_reals["real_name"]],
            real.set_index("name").loc[groups["DFD"].drop_duplicates("real_name")["real_name"]],
            models, [f"face_{m}" for m in Q123] + q5.PRIMARY)
    if not args.dry_run:
        report["matching"] = matching(gen[gen["split"] == "test"], real[real["split"] == "test"])
    report["unpaired"] = unpaired(gen[gen["split"] == test], real[real["split"] == test], models, frozen["directions"])

    results = extract_part2.folders(args.compression)[1]
    out = results / ("dry_run_report.json" if args.dry_run else "test_report.json")
    out.write_text(json.dumps(report, indent=1, default=float))
    print(f"Saved {out}")
    for name, res in report["detectors"].items():
        line = ", ".join(f"{g}: {r['mean_auc']:.3f}" for g, r in res.items() if "mean_auc" in r)
        print(f"  {name:14s} mean AUC  {line}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze Part 2, then score its test set once.")
    parser.add_argument("step", choices=["freeze", "score"])
    parser.add_argument("--dry-run", action="store_true", help="use val in place of test (development only)")
    parser.add_argument("--compression", choices=sorted(extract_part2.COMPRESSION), default="c23")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.dry_run and args.compression != "c23":
        print("The dry run covers the main version only.")
        return 1
    return freeze(args) if args.step == "freeze" else score(args)


if __name__ == "__main__":
    sys.exit(main())
