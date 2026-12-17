"""Evaluate how well rPPG features separate real from manipulated videos.

    python evaluate.py results/features_c23.csv
    python evaluate.py results/features_c23.csv --cache cache/c23   # also draw an example pair

Two analyses:
1. Paired tests. Every fake in FaceForensics++ is built on a real "target" video.
   Comparing each fake with its own target controls for the person, camera and
   lighting, so differences come from the manipulation itself.
2. Classification. Logistic regression with cross-validation where a real video
   and every fake derived from it always fall in the same fold (no identity
   leakage). Repeated with different fold assignments to get a spread.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rppg.features import FLICKER_FEATURES, GLOBAL_SNR_FEATURES, PULSE_FEATURES

FEATURE_SETS = {
    "global SNR": GLOBAL_SNR_FEATURES,
    "pulse": PULSE_FEATURES,
    "pulse + flicker": PULSE_FEATURES + FLICKER_FEATURES,
}
FAKES = ["Deepfakes", "NeuralTextures"]
TASKS = {"real vs Deepfakes": ["Deepfakes"],
         "real vs NeuralTextures": ["NeuralTextures"],
         "real vs both": FAKES}


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """False-discovery-rate adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out


def paired_tests(df: pd.DataFrame, features: list) -> pd.DataFrame:
    real = df[df["manipulation"] == "original"].set_index("video")
    rows = []
    for manip in FAKES:
        fake = df[df["manipulation"] == manip]
        fake = fake[fake["target"].isin(real.index)]
        for feat in features:
            a = real.loc[fake["target"], feat].to_numpy(float)
            b = fake[feat].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            diff = b - a
            p = wilcoxon(b, a).pvalue if np.any(diff != 0) else 1.0
            rows.append({"manipulation": manip, "feature": feat, "n_pairs": len(diff),
                         "median_real": np.median(a), "median_fake": np.median(b),
                         "median_diff": np.median(diff), "fake_lower_frac": np.mean(diff < 0),
                         "p": p})
    out = pd.DataFrame(rows)
    out["q"] = benjamini_hochberg(out["p"].to_numpy())
    return out.sort_values(["manipulation", "p"])


def single_feature_auc(df: pd.DataFrame, features: list) -> pd.DataFrame:
    rows = []
    for task, fakes in TASKS.items():
        sub = df[df["manipulation"].isin(["original"] + fakes)]
        for feat in features:
            ok = sub[feat].notna()
            auc = roc_auc_score(sub.loc[ok, "label"], sub.loc[ok, feat])
            rows.append({"task": task, "feature": feat, "auc": max(auc, 1 - auc),
                         "direction": "higher in fakes" if auc >= 0.5 else "lower in fakes"})
    return pd.DataFrame(rows).sort_values(["task", "auc"], ascending=[True, False])


def cross_validated_auc(sub: pd.DataFrame, features: list, n_splits: int = 5,
                        repeats: int = 20, seed: int = 0) -> dict:
    X = sub[features].to_numpy(float)
    y = sub["label"].to_numpy()
    groups = sub["group"].astype(str).to_numpy()
    aucs, coefs = [], []
    oof_mean = np.zeros(len(sub))
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        oof = np.zeros(len(sub))
        for train, test in cv.split(X, y, groups):
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced"))
            model.fit(X[train], y[train])
            oof[test] = model.predict_proba(X[test])[:, 1]
            coefs.append(model[-1].coef_[0])
        aucs.append(roc_auc_score(y, oof))
        oof_mean += oof / repeats
    return {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
            "auc_runs": aucs, "oof": oof_mean, "y": y,
            "coef": dict(zip(features, np.mean(coefs, axis=0).round(3).tolist()))}


def label_shuffle_auc(sub: pd.DataFrame, features: list, runs: int = 20, seed: int = 100) -> float:
    """Same pipeline with randomly shuffled labels: what "no signal" scores at this sample size."""
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(runs):
        shuffled = sub.copy()
        shuffled["label"] = rng.permutation(shuffled["label"].to_numpy())
        aucs.append(cross_validated_auc(shuffled, features, repeats=1, seed=int(rng.integers(1e6)))["auc_mean"])
    return float(np.mean(aucs))


def plot_roc(results: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(TASKS), figsize=(5 * len(TASKS), 4.6))
    colors = {"global SNR": "tab:gray", "pulse": "tab:blue", "pulse + flicker": "tab:orange"}
    for ax, task in zip(axes, TASKS):
        for name, res in results[task].items():
            fpr, tpr, _ = roc_curve(res["y"], res["oof"])
            ax.plot(fpr, tpr, color=colors[name], lw=2,
                    label=f"{name}: {res['auc_mean']:.2f} ± {res['auc_std']:.2f}")
        ax.plot([0, 1], [0, 1], color="lightgray", ls="--", lw=1)
        ax.set_title(task)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.legend(title="AUC", fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_features(df: pd.DataFrame, features: list, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["original"] + FAKES
    colors = ["tab:green", "tab:red", "tab:purple"]
    fig, axes = plt.subplots(1, len(features), figsize=(3.4 * len(features), 4))
    rng = np.random.default_rng(0)
    for ax, feat in zip(np.atleast_1d(axes), features):
        data = [df.loc[df["manipulation"] == m, feat].dropna().to_numpy() for m in order]
        ax.boxplot(data, widths=0.5, showfliers=False)
        for i, (d, c) in enumerate(zip(data, colors), 1):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=9, alpha=0.6, color=c)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(["real", "Deepfakes", "NeuralTex."], fontsize=9)
        ax.set_title(feat, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_paired(df: pd.DataFrame, path: str) -> None:
    """Each line is one fake joined to its own real target video."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    real = df[df["manipulation"] == "original"].set_index("video")
    panels = [("NeuralTextures", "cheek pulse amplitude", lambda d: (d["amp_lc"] + d["amp_rc"]) / 2),
              ("NeuralTextures", "forehead pulse amplitude", lambda d: d["amp_fh"]),
              ("Deepfakes", "cheek color flicker (> 4 Hz)", lambda d: (d["flicker_lc"] + d["flicker_rc"]) / 2)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4))
    for ax, (manip, title, value) in zip(axes, panels):
        fake = df[(df["manipulation"] == manip) & df["target"].isin(real.index)]
        a = value(real.loc[fake["target"]]).to_numpy()
        b = value(fake).to_numpy()
        down = b < a
        for ai, bi, d in zip(a, b, down):
            ax.plot([0, 1], [ai, bi], color="tab:blue" if d else "tab:red", alpha=0.25, lw=1)
        ax.plot([0, 1], [np.median(a), np.median(b)], color="black", lw=3, marker="o")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["real", manip])
        ax.set_xlim(-0.3, 1.3)
        share, word = (down.mean(), "lower") if down.mean() >= 0.5 else (1 - down.mean(), "higher")
        p = wilcoxon(b, a).pvalue
        ax.set_title(f"{title}\n{word} in fake for {share:.0%} of {len(a)} pairs (p = {p:.1g})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_example_pair(df: pd.DataFrame, cache_dir: str, path: str, method: str = "pos",
                      seconds: float = 10.0) -> str:
    """Forehead vs cheek pulse in a real video and its NeuralTextures fake, on one scale.
    Uses the pair whose change in forehead/cheek amplitude ratio is closest to the median."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rppg.dsp import bandpass
    from rppg.methods import METHODS

    real = df[df["manipulation"] == "original"].set_index("video")
    fake = df[(df["manipulation"] == "NeuralTextures") & df["target"].isin(real.index)].copy()
    fake["diff"] = (fake["amp_ratio_fh_cheeks"].to_numpy()
                    - real.loc[fake["target"], "amp_ratio_fh_cheeks"].to_numpy())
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
    titles = [f"real (video {pick['target']})", f"NeuralTextures fake (video {pick['video']}, mouth region re-rendered)"]
    for ax, (t, fh, ch), title in zip(axes, signals, titles):
        ax.plot(t, fh, color="tab:blue", lw=1.3, label=f"forehead (amplitude {fh.std():.3f})")
        ax.plot(t, ch, color="tab:red", lw=1.3, alpha=0.85, label=f"cheeks (amplitude {ch.std():.3f})")
        ax.set_ylim(-lim, lim)
        ax.set_yticks([])
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return f"{pick['target']} vs NeuralTextures {pick['video']}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features_csv")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--cache", help="trace cache dir (e.g. cache/c23) to draw an example pair")
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args()

    df = pd.read_csv(args.features_csv, dtype={"video": str, "target": str, "group": str})
    df = df[df["error"].fillna("").astype(str) == ""]
    tag = os.path.splitext(os.path.basename(args.features_csv))[0].replace("features_", "")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{len(df)} videos: " + ", ".join(f"{k} {v}" for k, v in df["manipulation"].value_counts().items()))

    all_feats = PULSE_FEATURES + FLICKER_FEATURES
    paired = paired_tests(df, all_feats)
    paired.to_csv(os.path.join(args.out_dir, f"paired_tests_{tag}.csv"), index=False)
    single = single_feature_auc(df, all_feats)
    single.to_csv(os.path.join(args.out_dir, f"single_feature_auc_{tag}.csv"), index=False)

    results, summary = {}, {}
    for task, fakes in TASKS.items():
        sub = df[df["manipulation"].isin(["original"] + fakes)].reset_index(drop=True)
        results[task] = {name: cross_validated_auc(sub, feats, repeats=args.repeats)
                         for name, feats in FEATURE_SETS.items()}
        summary[task] = {name: {"auc_mean": r["auc_mean"], "auc_std": r["auc_std"], "coef": r["coef"]}
                         for name, r in results[task].items()}
        summary[task]["shuffled labels (pulse + flicker)"] = {
            "auc_mean": label_shuffle_auc(sub, FEATURE_SETS["pulse + flicker"])}

    plot_roc(results, os.path.join(args.out_dir, f"roc_{tag}.png"))
    key = ["snr_all", "corr_fh_cheeks", "coh_fh_cheeks", "amp_ratio_fh_cheeks", "flicker_fh"]
    plot_features(df, key, os.path.join(args.out_dir, f"features_{tag}.png"))
    plot_paired(df, os.path.join(args.out_dir, f"paired_{tag}.png"))
    example = None
    if args.cache:
        example = plot_example_pair(df, args.cache, os.path.join(args.out_dir, f"example_pair_{tag}.png"))

    with open(os.path.join(args.out_dir, f"metrics_{tag}.json"), "w") as fh:
        json.dump({"n_videos": int(len(df)), "classification": summary, "example_pair": example}, fh, indent=2)

    print("\ncross-validated AUC (mean ± sd over repeated source-disjoint splits)")
    for task in TASKS:
        print(f"  {task}")
        for name, r in summary[task].items():
            sd = f" ± {r['auc_std']:.3f}" if "auc_std" in r else ""
            print(f"    {name:<36} {r['auc_mean']:.3f}{sd}")
    print("\npaired tests, fake vs its own real target (q = FDR-adjusted p)")
    cols = ["manipulation", "feature", "median_real", "median_fake", "fake_lower_frac", "p", "q"]
    print(paired[paired["q"] < 0.05][cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
