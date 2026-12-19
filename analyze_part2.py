"""Part 2 development analysis: train and val only.

    python analyze_part2.py

Computes every measure for every extracted train and val clip (saved to
results/part2/measures_dev.csv), then development versions of the protocol's
analyses:

- Q1-Q3 paired comparisons per generator and mode: each generated clip against
  its own source video at the matched frame rate (train and val pooled), also
  with real frames averaged and with each measure adjusted for face size
- separation of each measure on val, with its direction taken from train, for
  the face and for the background, full-frame and frame-shuffle controls
- detectors (face, background, format only, and the CLIP reference once
  extract_clip.py has run), trained on train and scored on val, both on the
  same generators and with each generator left out

Q1 thresholds and the RGB signature are fitted on real train clips only.
Nothing here reads the test split. Results go to results/part2/dev_report.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import benjamini_hochberg, make_model
from make_part2_splits import CLIP_LIST, GENERATOR_FPS, HELD_OUT
from rppg.part2 import clip_measures, rate_group

RESULTS = Path("results/part2")
CLIP_PACK = RESULTS / "clip_train_val.npz"
SETS = ("face", "background", "frame", "shuffled")
QUESTIONS = {"Q1": ["snr", "peak_ratio"],
             "Q2": ["rate_gap", "coherence", "amp_ratio", "harmonic", "rgb_dist"],
             "Q3": ["flicker_g", "flicker_ratio", "flicker_vs_bg"]}
DETECTOR = ["snr", "peak_ratio", "rate_gap", "coherence", "amp_ratio", "harmonic", "rgb_dist",
            "flicker_r", "flicker_g", "flicker_b", "flicker_ratio"]
FORMAT = ["width", "height", "face_pixels", "brightness", "motion"]
WITHOUT_PARTS = [c for c in DETECTOR if c not in ("rate_gap", "coherence", "amp_ratio", "flicker_ratio")]
DETECTORS = {"face": [f"face_{c}" for c in DETECTOR],
             # the background patches and the full frame, which has no parts to compare
             "background": [f"background_{c}" for c in DETECTOR] + [f"frame_{c}" for c in WITHOUT_PARTS],
             "format": FORMAT}
Q1_PERCENTILE = 10


def _measure(job):
    path, name = job
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return {"name": name, **clip_measures(np.load(path), name)}
        except Exception as err:  # reported, not fatal
            return {"name": name, "error": f"{type(err).__name__}: {err}"}


def load_measures(cache: Path, out: Path, workers: int, names: set | None = None) -> pd.DataFrame:
    """Measures of every cached clip (or only those in `names`), saved to `out` and read back from it."""
    if out.exists():
        return pd.read_csv(out)
    jobs = [(str(p), p.stem) for kind in ("generated", "real") for p in sorted((cache / kind).glob("*.npz"))
            if names is None or p.stem in names]
    with Pool(workers) as pool:
        rows = pool.map(_measure, jobs, chunksize=16)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


def tables(measures: pd.DataFrame):
    """Generated clips with their matched real traces, plus all real traces."""
    with CLIP_LIST.open(newline="") as f:
        clips = pd.DataFrame([r for r in csv.DictReader(f) if r["split"] in ("train", "val")])
    clips["name"] = clips["clip"].map(lambda p: Path(p).stem)
    clips["real_step"] = clips["real_step"].astype(int)
    clips = clips.rename(columns={"real_fps": "source_fps"})
    m = measures.set_index("name")
    if "error" in m:
        m = m[m["error"].isna()]
    gen = clips.join(m, on="name", how="inner")

    split_of = clips.drop_duplicates("source").set_index("source")["split"]
    real = m[m.index.str.contains("__step")].copy()
    real["source"] = real.index.str.split("__step").str[0]
    real["step"] = real.index.str.extract(r"__step(\d+)", expand=False).astype(int).values
    real["average"] = real.index.str.endswith("_avg")
    real["split"] = real["source"].map(split_of)
    return gen, real.reset_index()


def add_q1_and_signature(gen: pd.DataFrame, real: pd.DataFrame) -> dict:
    """Q1 thresholds and the RGB signature, both fitted on plain real train traces, then applied to everything."""
    fit = real[(real["split"] == "train") & ~real["average"]]
    thresholds = {int(g): float(np.percentile(d["face_snr"], Q1_PERCENTILE)) for g, d in fit.groupby("rate_group")}
    for df in (gen, real):
        df["q1_pass"] = df["face_snr"] >= df["rate_group"].map(thresholds)
    ref = fit[fit["face_snr"] >= fit["rate_group"].map(thresholds)][["face_rgb_rg", "face_rgb_bg"]].to_numpy()
    mean, inv = ref.mean(axis=0), np.linalg.inv(np.cov(ref.T))
    for df in (gen, real):
        for s in SETS:
            d = df[[f"{s}_rgb_rg", f"{s}_rgb_bg"]].to_numpy() - mean
            df[f"{s}_rgb_dist"] = np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))
    return {"q1_thresholds_db": thresholds, "rgb_signature_mean": mean.tolist(), "rgb_signature_n": len(ref)}


def face_size_fits(real: pd.DataFrame, columns: list) -> dict:
    """Slope of each measure on log face size, fitted on plain real train clips only."""
    fit = real[(real["split"] == "train") & ~real["average"]]
    size = np.log(fit["face_pixels"])
    slopes = {}
    for col in columns:
        ok = np.isfinite(fit[col]) & np.isfinite(size)
        if ok.sum() >= 30:
            slopes[col] = float(np.polyfit(size[ok], fit.loc[ok, col], 1)[0])
    return slopes


def size_adjusted(df: pd.DataFrame, slopes: dict) -> pd.DataFrame:
    """Each measure minus its face-size trend. Only differences between clips are used, so no centering."""
    out = df.copy()
    for col, slope in slopes.items():
        out[col] = df[col] - slope * np.log(df["face_pixels"])
    return out


def pairs(gen: pd.DataFrame, real: pd.DataFrame, average: bool = False) -> pd.DataFrame:
    r = real[real["average"] == average].set_index(["source", "step"])
    if average:  # step 1 has no averaged version: the plain trace is the same thing
        plain = real[~real["average"] & (real["step"] == 1)].set_index(["source", "step"])
        r = pd.concat([r, plain])
    matched = r.reindex(list(zip(gen["source"], gen["real_step"])))
    matched.index = gen.index
    return gen.join(matched.add_prefix("real_")).dropna(subset=["real_name"])


def paired_tests(p: pd.DataFrame) -> list:
    rows = []
    for question, names in QUESTIONS.items():
        found = []
        for (mode, generator), d in p.groupby(["mode", "generator"]):
            if question == "Q2":
                d = d[d["q1_pass"] & d["real_q1_pass"]]
            for name in names:
                col = f"face_{name}"
                if col not in d:
                    continue
                diff = (d[col] - d[f"real_{col}"]).dropna()
                if len(diff) < 10:
                    continue
                stat = wilcoxon(diff) if (diff != 0).any() else None
                found.append({"question": question, "measure": name, "mode": mode, "generator": generator,
                              "n": int(len(diff)), "median_change": float(diff.median()),
                              "share_higher": float((diff > 0).mean()),
                              "p": float(stat.pvalue) if stat else 1.0})
        q = benjamini_hochberg(np.array([r["p"] for r in found])) if found else []
        for r, qv in zip(found, q):
            r["q"] = float(qv)
        rows += found
    return rows


def separation(p: pd.DataFrame) -> list:
    """Val AUC of each measure, oriented by the direction seen on train, for each region set."""
    rows = []
    for (mode, generator), d in p.groupby(["mode", "generator"]):
        tr, va = d[d["split"] == "train"], d[d["split"] == "val"]
        for name in sum(QUESTIONS.values(), []):
            row = {"mode": mode, "generator": generator, "measure": name}
            for s in SETS:
                col = f"{s}_{name}"
                if col not in d or tr[col].isna().all() or va[col].isna().all():
                    continue
                sign = np.sign(np.nanmedian(tr[col]) - np.nanmedian(tr[f"real_{col}"]))
                sign = sign if np.isfinite(sign) and sign != 0 else 1.0
                pos, neg = va[col].dropna(), va[f"real_{col}"].dropna()
                if len(pos) >= 10 and len(neg) >= 10:
                    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
                    row[s] = float(roc_auc_score(y, sign * np.r_[pos, neg]))
            rows.append(row)
    return rows


def clip_model():
    """The CLIP reference's classifier: logistic regression with C = 1 (protocol, Q4), on
    standardized embeddings, with the same class weighting as the other detectors."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))


def with_clip(p: pd.DataFrame, pack: Path = CLIP_PACK) -> tuple[pd.DataFrame, list]:
    """The pairs table with every clip's CLIP embedding added, on the generated and the real side."""
    with np.load(pack) as z:
        emb = pd.DataFrame(z["embedding"], index=z["name"],
                           columns=[f"clip_{i}" for i in range(z["embedding"].shape[1])])
    return p.join(emb, on="name").join(emb.add_prefix("real_"), on="real_name"), list(emb.columns)


def _xy(p: pd.DataFrame, cols: list):
    real_cols = [f"real_{c}" for c in cols]
    gen_x = p[cols].to_numpy(float)
    real = p[real_cols + ["real_name"]].drop_duplicates("real_name")
    x = np.vstack([gen_x, real[real_cols].to_numpy(float)])
    y = np.r_[np.ones(len(gen_x)), np.zeros(len(real))]
    groups = np.r_[p["source"].to_numpy(), real["real_name"].str.split("__step").str[0].to_numpy()]
    return x, y, groups


def _bootstrap_auc(y, score, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in ids}
    aucs = []
    for _ in range(n):
        take = np.concatenate([index[g] for g in rng.choice(ids, len(ids))])
        if len(np.unique(y[take])) == 2:
            aucs.append(roc_auc_score(y[take], score[take]))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def detectors(p: pd.DataFrame, sets: dict = DETECTORS, shuffles: int = 10, models: dict | None = None) -> dict:
    """Each feature set's detector, trained on train and scored on val: on the generators
    it was trained on and with each generator left out, plus the shuffled-label check.
    `models` gives a set its own classifier; the others use Part 1's model."""
    generators = sorted(g for g in p["generator"].unique() if g not in HELD_OUT)
    out = {}
    for label, cols in sets.items():
        new_model = (models or {}).get(label, make_model)
        res = {}
        for held in [None] + generators:
            xtr, ytr, _ = _xy(p[(p["split"] == "train") & (p["generator"] != held)], cols)
            model = new_model().fit(xtr, ytr)
            for g in ([held] if held else generators):
                xte, yte, gte = _xy(p[(p["split"] == "val") & (p["generator"] == g)], cols)
                score = model.predict_proba(xte)[:, 1]
                key = f"{'left out' if held else 'seen'}: {g}"
                res[key] = {"auc": float(roc_auc_score(yte, score)), "auc_95": _bootstrap_auc(yte, score, gte),
                            "balanced_accuracy": float(balanced_accuracy_score(yte, score >= 0.5)),
                            "n_generated": int(yte.sum()), "n_real": int((1 - yte).sum())}
        if shuffles:
            rng, aucs = np.random.default_rng(0), []
            xtr, ytr, _ = _xy(p[p["split"] == "train"], cols)
            xte, yte, _ = _xy(p[p["split"] == "val"], cols)
            for _ in range(shuffles):
                aucs.append(roc_auc_score(yte, new_model().fit(xtr, rng.permutation(ytr)).predict_proba(xte)[:, 1]))
            res["shuffled labels"] = {"mean_auc": float(np.mean(aucs)), "aucs": [float(a) for a in aucs]}
        out[label] = res
    return out


def pass_rates(gen: pd.DataFrame, real: pd.DataFrame) -> dict:
    val_gen, val_real = gen[gen["split"] == "val"], real[(real["split"] == "val") & ~real["average"]]
    rates = {f"real, {g} fps group": float(d["q1_pass"].mean()) for g, d in val_real.groupby("rate_group")}
    rates.update({f"{m} {g}": float(d["q1_pass"].mean()) for (m, g), d in val_gen.groupby(["mode", "generator"])})
    return rates


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 2 development analysis (train and val).")
    parser.add_argument("--cache", type=Path, default=Path("cache/part2"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--shuffles", type=int, default=10)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    measures = load_measures(args.cache, RESULTS / "measures_dev.csv", args.workers)
    gen, real = tables(measures)
    report = {"n_generated": len(gen), "n_real_traces": len(real)}
    report.update(add_q1_and_signature(gen, real))
    plain, averaged = pairs(gen, real), pairs(gen, real, average=True)
    report["q1_pass_rates_val"] = pass_rates(gen, real)
    report["paired"] = paired_tests(plain)
    report["paired_filtered"] = paired_tests(averaged)
    slopes = face_size_fits(real, [f"face_{name}" for name in sum(QUESTIONS.values(), [])])
    report["face_size_slopes"] = slopes
    report["paired_face_size"] = paired_tests(pairs(size_adjusted(gen, slopes), size_adjusted(real, slopes)))
    report["separation_val"] = separation(plain)
    sets, models = dict(DETECTORS), {}
    if CLIP_PACK.exists():
        plain, sets["clip"] = with_clip(plain)
        models["clip"] = clip_model
    report["detectors"] = detectors(plain, sets, args.shuffles, models)
    out = RESULTS / "dev_report.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
