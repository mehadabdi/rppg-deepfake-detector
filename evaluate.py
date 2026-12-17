"""Evaluate how well rPPG features separate real from manipulated videos.

    python evaluate.py results/features_c23_landmarks.csv --cache cache/c23_landmarks
    python evaluate.py results/features_c23_landmarks.csv --dev-pairs splits/dev_pairs.txt

1. Paired tests. Every fake in FaceForensics++ is built on a real "target" video.
   Comparing each fake with its own target controls for the person, camera and
   lighting, so differences come from the manipulation itself.
2. Classification, cross-validated so that a real video and every fake made
   from it always land in the same fold (no identity leakage), repeated over
   different fold assignments. The model averages a logistic regression and a
   random forest.
3. Held-out test (--dev-pairs). Steps 1 and 2 run on the development pairs only.
   The model is then fit on them and scored once on every other pair, and the
   two main paired findings from development are re-tested on the new pairs.
   The headline estimate, fixed before the test, rotates an 80/20 split over all
   pairs and scores only the new ones, so each model trains on far more videos.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rppg.features import GLOBAL_SNR, feature_columns

FAKES = ["Deepfakes", "NeuralTextures"]
TASKS = {"real vs Deepfakes": ["Deepfakes"],
         "real vs NeuralTextures": ["NeuralTextures"],
         "real vs both": FAKES}
SET_COLORS = {"global SNR": "#999999", "pulse": "#257de0", "color noise": "#00b894",
              "pulse + color noise": "#f47230",
              "80/20 rotation": "#f47230", "fit on development pairs": "#257de0"}
MAIN_SET = "pulse + color noise"

# Found on the development pairs, fixed before the held-out videos were downloaded.
# (manipulation, feature, direction in fakes, label)
KEY_FINDINGS = [
    ("NeuralTextures", "pulse_amp_cheeks_vs_fh", "less", "cheek pulse ÷ forehead pulse"),
    ("Deepfakes", "noise_hf_cheeks_vs_fh", "greater", "cheek color noise ÷ forehead color noise"),
]
CONTROLS = [
    ("NeuralTextures", "pulse_amp_fh", "two-sided", "forehead pulse"),
    ("Deepfakes", "noise_hf_fh", "two-sided", "forehead color noise"),
]


def feature_sets(columns) -> dict:
    sets = {"global SNR": [c for c in GLOBAL_SNR if c in columns],
            "pulse": feature_columns(columns, "pulse"),
            "color noise": feature_columns(columns, "color noise"),
            MAIN_SET: feature_columns(columns, "pulse", "color noise")}
    return {name: feats for name, feats in sets.items() if feats}


def make_model(seed: int = 0) -> VotingClassifier:
    """Average of a strongly regularized logistic regression and a random forest.
    The linear model is better at Deepfakes, the forest at NeuralTextures."""
    linear = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced"))
    forest = make_pipeline(SimpleImputer(strategy="median"),
                           RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                                  n_jobs=-1, random_state=seed))
    return VotingClassifier([("linear", linear), ("forest", forest)], voting="soft")


def task_subset(df: pd.DataFrame, fakes: list) -> pd.DataFrame:
    return df[df["manipulation"].isin(["original"] + fakes)].reset_index(drop=True)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """False-discovery-rate adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out


def _pairs(df: pd.DataFrame, manip: str, feat: str):
    """(real target value, fake value) for every fake whose target is present."""
    real = df[df["manipulation"] == "original"].set_index("video")
    fake = df[(df["manipulation"] == manip) & df["target"].isin(real.index)]
    a = real.loc[fake["target"], feat].to_numpy(float)
    b = fake[feat].to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


def paired_tests(df: pd.DataFrame, features: list) -> pd.DataFrame:
    rows = []
    for manip in FAKES:
        for feat in features:
            a, b = _pairs(df, manip, feat)
            diff = b - a
            p = wilcoxon(b, a).pvalue if np.any(diff != 0) else 1.0
            rows.append({"manipulation": manip, "feature": feat, "n_pairs": len(diff),
                         "median_real": np.median(a), "median_fake": np.median(b),
                         "median_diff": np.median(diff), "fake_lower_frac": np.mean(diff < 0), "p": p})
    out = pd.DataFrame(rows)
    out["q"] = benjamini_hochberg(out["p"].to_numpy())
    return out.sort_values(["manipulation", "p"])


def single_feature_auc(df: pd.DataFrame, features: list) -> pd.DataFrame:
    rows = []
    for task, fakes in TASKS.items():
        sub = task_subset(df, fakes)
        for feat in features:
            ok = sub[feat].notna()
            auc = roc_auc_score(sub.loc[ok, "label"], sub.loc[ok, feat])
            rows.append({"task": task, "feature": feat, "auc": max(auc, 1 - auc),
                         "direction": "higher in fakes" if auc >= 0.5 else "lower in fakes"})
    return pd.DataFrame(rows).sort_values(["task", "auc"], ascending=[True, False])


def cross_validated(sub: pd.DataFrame, features: list, n_splits: int = 5,
                    repeats: int = 10, seed: int = 0) -> dict:
    X = sub[features].to_numpy(float)
    y = sub["label"].to_numpy()
    groups = sub["group"].astype(str).to_numpy()
    aucs, accs = [], []
    oof_mean = np.zeros(len(sub))
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        oof = np.zeros(len(sub))
        for train, test in cv.split(X, y, groups):
            model = make_model(seed + r).fit(X[train], y[train])
            oof[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, oof))
        accs.append(balanced_accuracy_score(y, oof >= 0.5))
        oof_mean += oof / repeats
    return {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
            "accuracy_mean": float(np.mean(accs)), "oof": oof_mean, "y": y}


def label_shuffle_auc(sub: pd.DataFrame, features: list, runs: int = 10, seed: int = 100) -> float:
    """Same pipeline with shuffled labels: what "no signal" scores at this sample size."""
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(runs):
        shuffled = sub.copy()
        shuffled["label"] = rng.permutation(shuffled["label"].to_numpy())
        aucs.append(cross_validated(shuffled, features, repeats=1, seed=int(rng.integers(1e6)))["auc_mean"])
    return float(np.mean(aucs))


def dev_mask(df: pd.DataFrame, pairs_file: str) -> np.ndarray:
    """True for videos in a development pair (an original or any fake made from it)."""
    with open(pairs_file) as fh:
        ids = {i for line in fh if line.strip() and not line.startswith("#")
               for i in line.split()[0].split("_")}
    touches = df["video"].str.split("_").apply(lambda parts: bool(ids.intersection(parts)))
    dev_groups = set(df.loc[touches, "group"])
    mixed = df[df["group"].isin(dev_groups) & ~touches]
    if len(mixed):
        raise ValueError(f"groups mix development and held-out videos: {sorted(mixed['group'].unique())[:5]}")
    return df["group"].isin(dev_groups).to_numpy()


def _bootstrap_ci(y, score, groups, metric, n: int = 2000, seed: int = 0):
    """95% interval from resampling whole groups (a real video together with its fakes)."""
    rng = np.random.default_rng(seed)
    labels = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in labels}
    stats = []
    for _ in range(n):
        idx = np.concatenate([index[g] for g in rng.choice(labels, len(labels))])
        if len(np.unique(y[idx])) == 2:
            stats.append(metric(y[idx], score[idx]))
    return [float(v) for v in np.percentile(stats, [2.5, 97.5])]


def holdout_test(dev: pd.DataFrame, test: pd.DataFrame, features: list) -> dict:
    out = {}
    for task, fakes in TASKS.items():
        train, held = task_subset(dev, fakes), task_subset(test, fakes)
        model = make_model().fit(train[features].to_numpy(float), train["label"].to_numpy())
        score = model.predict_proba(held[features].to_numpy(float))[:, 1]
        y, g = held["label"].to_numpy(), held["group"].astype(str).to_numpy()
        acc = lambda yy, s: balanced_accuracy_score(yy, s >= 0.5)
        out[task] = {"n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
                     "auc": float(roc_auc_score(y, score)), "auc_ci": _bootstrap_ci(y, score, g, roc_auc_score),
                     "accuracy": float(acc(y, score)), "accuracy_ci": _bootstrap_ci(y, score, g, acc),
                     "y": y, "score": score}
    return out


def pooled_cross_validated(dev: pd.DataFrame, test: pd.DataFrame, features: list,
                           n_splits: int = 5, repeats: int = 5, seed: int = 0) -> dict:
    """Source-disjoint 5-fold cross-validation over development and held-out pairs
    together, scored only on held-out videos. Each model trains on about 80% of all
    pairs; no video is scored by a model that saw it or its source pair, and the
    held-out pairs played no part in choosing the method."""
    out = {}
    for task, fakes in TASKS.items():
        parts = [task_subset(dev, fakes), task_subset(test, fakes)]
        data = pd.concat(parts, ignore_index=True)
        held = np.r_[np.zeros(len(parts[0]), bool), np.ones(len(parts[1]), bool)]
        X, y = data[features].to_numpy(float), data["label"].to_numpy()
        groups = data["group"].astype(str).to_numpy()
        aucs, accs, oof_mean = [], [], np.zeros(len(data))
        for r in range(repeats):
            oof = np.zeros(len(data))
            for train, part in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed + r).split(X, y, groups):
                oof[part] = make_model(seed + r).fit(X[train], y[train]).predict_proba(X[part])[:, 1]
            aucs.append(roc_auc_score(y[held], oof[held]))
            accs.append(balanced_accuracy_score(y[held], oof[held] >= 0.5))
            oof_mean += oof / repeats
        acc = lambda yy, s: balanced_accuracy_score(yy, s >= 0.5)
        yh, sh, gh = y[held], oof_mean[held], groups[held]
        out[task] = {"n_real": int((yh == 0).sum()), "n_fake": int((yh == 1).sum()),
                     "train_videos_per_fold": int(round(len(data) * (n_splits - 1) / n_splits)),
                     "auc": float(np.mean(aucs)), "auc_ci": _bootstrap_ci(yh, sh, gh, roc_auc_score),
                     "accuracy": float(np.mean(accs)), "accuracy_ci": _bootstrap_ci(yh, sh, gh, acc),
                     "y": yh, "score": sh}
    return out


def check_findings(df: pd.DataFrame) -> list:
    rows = []
    for manip, feat, side, label in KEY_FINDINGS + CONTROLS:
        a, b = _pairs(df, manip, feat)
        rows.append({"manipulation": manip, "feature": feat, "label": label, "test": side,
                     "n_pairs": len(a), "median_ratio": float(np.exp(np.median(b - a))),
                     "fake_lower_frac": float(np.mean(b < a)),
                     "p": float(wilcoxon(b, a, alternative=side).pvalue)})
    return rows


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_roc(curves: dict, path: str, title_suffix: str = "") -> None:
    """curves[task][name] = (y, score, legend label)"""
    plt = _plt()
    fig, axes = plt.subplots(1, len(TASKS), figsize=(5 * len(TASKS), 4.6))
    for ax, task in zip(axes, TASKS):
        for name, (y, score, label) in curves[task].items():
            fpr, tpr, _ = roc_curve(y, score)
            ax.plot(fpr, tpr, color=SET_COLORS.get(name, "black"), lw=2, label=f"{name}: {label}")
        ax.plot([0, 1], [0, 1], color="lightgray", ls="--", lw=1)
        ax.set_title(task + title_suffix)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.legend(title="AUC", fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_paired(df: pd.DataFrame, path: str) -> None:
    """Each line joins a fake to its own real target video. Ratios on a log scale."""
    plt = _plt()
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    panels = KEY_FINDINGS[:1] + CONTROLS[:1] + KEY_FINDINGS[1:] + CONTROLS[1:]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.1 * len(panels), 4.6))
    for ax, (manip, feat, side, label) in zip(axes, panels):
        a, b = _pairs(df, manip, feat)          # log values
        p = wilcoxon(b, a).pvalue
        lower = np.mean(b < a)
        for ai, bi in zip(np.exp(a), np.exp(b)):
            ax.plot([0, 1], [ai, bi], color="tab:blue" if bi < ai else "tab:red", alpha=0.25, lw=1)
        ax.plot([0, 1], np.exp([np.median(a), np.median(b)]), color="black", lw=3, marker="o")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("ratio (log scale)" if feat.endswith("_vs_fh") else "relative units (log scale)", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["real", manip])
        ax.set_xlim(-0.3, 1.3)
        if p < 0.05:
            share, word = (lower, "lower") if lower >= 0.5 else (1 - lower, "higher")
            verdict = f"{word} in fake for {share:.0%} of {len(a)} pairs (p = {p:.0e})"
        else:
            verdict = f"no clear change ({len(a)} pairs, p = {p:.2f})"
        ax.set_title(f"{label}\n{verdict}", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_example_pair(df: pd.DataFrame, cache_dir: str, path: str, method: str = "pos",
                      seconds: float = 10.0) -> str:
    """Forehead vs cheek pulse in a real video and its NeuralTextures fake, on one scale.
    Uses the pair whose change in cheek/forehead pulse is closest to the median change."""
    plt = _plt()
    from rppg.dsp import bandpass
    from rppg.methods import METHODS

    feat = "pulse_amp_cheeks_vs_fh"
    real = df[df["manipulation"] == "original"].set_index("video")
    fake = df[(df["manipulation"] == "NeuralTextures") & df["target"].isin(real.index)].copy()
    fake["diff"] = fake[feat].to_numpy() - real.loc[fake["target"], feat].to_numpy()
    pick = fake.iloc[(fake["diff"] - fake["diff"].median()).abs().argsort().iloc[0]]

    signals = []
    for manip, video in [("original", pick["target"]), ("NeuralTextures", pick["video"])]:
        z = np.load(os.path.join(cache_dir, f"{manip}__{video}.npz"))
        fps = float(z["fps"])
        n = int(seconds * fps)
        fh = bandpass(METHODS[method](z["forehead"][:n], fps), fps)
        ch = bandpass(METHODS[method]((z["left_cheek"][:n] + z["right_cheek"][:n]) / 2, fps), fps)
        signals.append((np.arange(n) / fps, fh, ch))
    lim = 1.1 * max(np.abs(np.concatenate([s[1], s[2]])).max() for s in signals)

    fig, axes = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True)
    titles = [f"real (video {pick['target']})",
              f"NeuralTextures fake (video {pick['video']}, lower face re-rendered)"]
    for ax, (t, fh, ch), title in zip(axes, signals, titles):
        ax.plot(t, fh, color="tab:blue", lw=1.3, label=f"forehead (amplitude {fh.std():.4f})")
        ax.plot(t, ch, color="tab:red", lw=1.3, alpha=0.85, label=f"cheeks (amplitude {ch.std():.4f})")
        ax.set_ylim(-lim, lim)
        ax.set_yticks([])
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return f"{pick['target']} vs NeuralTextures {pick['video']}"


def _strip(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ("oof", "y", "score")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features_csv")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--cache", help="trace cache dir (e.g. cache/c23_landmarks) to draw an example pair")
    ap.add_argument("--dev-pairs", help="file listing development pairs; every other pair becomes the held-out test")
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.features_csv, dtype={"video": str, "target": str, "group": str})
    df = df[df["error"].fillna("").astype(str) == ""] if "error" in df else df
    tag = os.path.splitext(os.path.basename(args.features_csv))[0].replace("features_", "")
    os.makedirs(args.out_dir, exist_ok=True)
    out = lambda name: os.path.join(args.out_dir, name)

    test = None
    if args.dev_pairs:
        is_dev = dev_mask(df, args.dev_pairs)
        df, test = df[is_dev].reset_index(drop=True), df[~is_dev].reset_index(drop=True)
        if len(test):
            print(f"held-out test: {len(test)} videos in {test['group'].nunique()} pairs, never used for development")
        else:
            print("no held-out videos yet (download more with: bash download_subset.sh 300)")
            test = None
    print(f"development: {len(df)} videos: " + ", ".join(f"{k} {v}" for k, v in df["manipulation"].value_counts().items()))

    sets = feature_sets(df.columns)
    features = sets[MAIN_SET]
    paired = paired_tests(df, features)
    paired.to_csv(out(f"paired_tests_{tag}.csv"), index=False)
    single_feature_auc(df, features).to_csv(out(f"single_feature_auc_{tag}.csv"), index=False)

    results, curves = {}, {}
    for task, fakes in TASKS.items():
        sub = task_subset(df, fakes)
        results[task] = {name: cross_validated(sub, feats, repeats=args.repeats) for name, feats in sets.items()}
        curves[task] = {name: (r["y"], r["oof"], f"{r['auc_mean']:.2f} ± {r['auc_std']:.2f}")
                        for name, r in results[task].items()}
        results[task]["shuffled labels"] = {"auc_mean": label_shuffle_auc(sub, features)}
    plot_roc(curves, out(f"roc_{tag}.png"), " (cross-validated)")
    plot_paired(df, out(f"paired_{tag}.png"))
    example = plot_example_pair(df, args.cache, out(f"example_pair_{tag}.png")) if args.cache else None

    metrics = {"n_videos": int(len(df)), "n_features": len(features),
               "cross_validated": {t: {n: _strip(r) for n, r in res.items()} for t, res in results.items()},
               "findings": check_findings(df), "example_pair": example}

    print("\ncross-validated, development pairs (mean over repeated source-disjoint splits)")
    for task, res in results.items():
        print(f"  {task}")
        for name, r in res.items():
            extra = f" ± {r['auc_std']:.3f}   balanced accuracy {r['accuracy_mean']:.1%}" if "auc_std" in r else ""
            print(f"    {name:<22} AUC {r['auc_mean']:.3f}{extra}")

    if test is not None:
        held = holdout_test(df, test, features)
        pooled = pooled_cross_validated(df, test, features)
        plot_roc({t: {"80/20 rotation": (pooled[t]["y"], pooled[t]["score"], f"{pooled[t]['auc']:.2f}"),
                      "fit on development pairs": (held[t]["y"], held[t]["score"], f"{held[t]['auc']:.2f}")}
                  for t in TASKS},
                 out(f"roc_holdout_{tag}.png"), " (held-out)")
        plot_paired(test, out(f"paired_holdout_{tag}.png"))
        metrics["holdout"] = {t: _strip(h) for t, h in held.items()}
        metrics["holdout_80_20"] = {t: _strip(h) for t, h in pooled.items()}
        metrics["holdout_findings"] = check_findings(test)
        for title, res in [("held-out, headline: 80/20 rotation over all pairs, scored on new pairs only", pooled),
                           ("held-out, strict: fit on development pairs, scored once on new pairs", held)]:
            print(f"\n{title}")
            for task, h in res.items():
                print(f"  {task:<24} AUC {h['auc']:.3f} [{h['auc_ci'][0]:.3f}, {h['auc_ci'][1]:.3f}]   "
                      f"balanced accuracy {h['accuracy']:.1%} [{h['accuracy_ci'][0]:.1%}, {h['accuracy_ci'][1]:.1%}]   "
                      f"({h['n_real']} real, {h['n_fake']} fake)")

    print("\nmain paired findings (fake vs its own real target)")
    for name, rows in [("development", metrics["findings"]), ("held-out", metrics.get("holdout_findings", []))]:
        for r in rows:
            word, share = (("higher", 1 - r["fake_lower_frac"]) if r["test"] == "greater"
                           else ("lower", r["fake_lower_frac"]))
            print(f"  {name:<12} {r['manipulation']:<15} {r['label']:<42} median ratio {r['median_ratio']:.2f}, "
                  f"{word} in fake for {share:.0%} of {r['n_pairs']} pairs, p = {r['p']:.1g} ({r['test']})")

    with open(out(f"metrics_{tag}.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)


if __name__ == "__main__":
    main()
