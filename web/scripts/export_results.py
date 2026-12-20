"""Write the numbers the website shows to web/src/data/results.json.

Only aggregate results go to the site: AUCs, intervals, shares, counts and
which checks passed. No clip, frame or per-video score from FaceForensics++,
DFD or SynthForensics leaves the repo.

    python web/scripts/export_results.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web/src/data/results.json"
ALPHA = 0.05
FURTHEST = ["a", "b", "c", "d", "pass"]

# Part 1's held-out test, as evaluate.py printed it (README, "Part 1 results").
PART1 = [
    {"comparison": "Real vs Deepfakes", "auc": 0.93, "auc_95": [0.91, 0.95], "balanced_accuracy": 0.85},
    {"comparison": "Real vs NeuralTextures", "auc": 0.84, "auc_95": [0.81, 0.87], "balanced_accuracy": 0.78},
    {"comparison": "Real vs both", "auc": 0.84, "auc_95": [0.82, 0.87], "balanced_accuracy": 0.76},
]

NAMES = {"cogvideox": "CogVideoX", "wan2-1": "Wan2.1", "skyreels-v2": "SkyReels-V2", "magi-1": "MAGI-1",
         "helios": "Helios", "self-forcing": "Self-Forcing", "ltx2-3": "LTX-2.3",
         "daVinci-MagiHuman": "daVinci-MagiHuman"}
HELD_OUT = {"ltx2-3", "daVinci-MagiHuman"}
DETECTORS = {"face": "Face", "background": "Background", "format": "Format only", "clip": "CLIP",
             "rhythm": "Rhythm", "face + rhythm": "Face + rhythm"}
SETS = {"development generators": "development", "held-out generators": "held_out", "DFD": "dfd"}
# The outside check's generators, by how the NFI's file names start.
OUTSIDE = {"sora": "Sora", "kling": "Kling", "luma": "Luma", "pika": "Pika", "pixverse": "PixVerse",
           "runway": "Runway"}


def rounded(x, digits=3):
    return [round(v, digits) for v in x] if isinstance(x, list) else round(x, digits)


def q5_verdicts(paired: dict) -> dict:
    """The protocol's reading rule, per generator and mode. A beat counts if one primary
    measure (a) separates, (b) vanishes when frames are shuffled, (c) survives identical
    re-encoding and (d) still separates once H.264 frame types are accounted for."""
    def index(name):
        return {(r["mode"], r["generator"], r["measure"]): r for r in paired[name]}
    as_is, shuffled, reencoded, typed = (index(n) for n in
                                         ("as is", "frames shuffled", "both re-encoded", "frame types accounted for"))
    verdicts = {}
    for key, a in as_is.items():
        mode, gen, _ = key
        same = lambda r: r is not None and r["q"] < ALPHA and (r["median_log_change"] > 0) == (a["median_log_change"] > 0)
        steps = [a["q"] < ALPHA,
                 key in shuffled and shuffled[key]["q"] >= ALPHA,
                 same(reencoded.get(key)),
                 same(typed.get(key))]
        outcome = next((letter for letter, ok in zip("abcd", steps) if not ok), "pass")
        # Keep the measure that got furthest through the checks ("pass" sorts after "d").
        verdicts[(mode, gen)] = max(verdicts.get((mode, gen), "a"), outcome, key=FURTHEST.index)
    return verdicts


def outside_generator(clip: str) -> str:
    """The commercial generator an NFI clip came from, read off its file name."""
    found = [name for prefix, name in OUTSIDE.items() if clip.lower().startswith(prefix)]
    if len(found) != 1:
        raise ValueError(f"can't tell which generator made {clip}")
    return found[0]


def outside_check(path: Path) -> dict | None:
    """How many clips each frozen detector called AI (a score of 0.5 or more) in the outside
    check, over all clips and per generator. The clips are the NFI's and Pexels', not from
    the restricted datasets, but only counts go to results.json."""
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    kinds = {kind: [c for c in report["clips"] if c["kind"] == kind] for kind in ("generated", "real")}
    called = lambda clips, key: sum(c[f"score_{key}"] >= 0.5 for c in clips)
    detectors = [{"key": key, "label": label, **{kind: called(clips, key) for kind, clips in kinds.items()}}
                 for key, label in DETECTORS.items()]
    for d in detectors:  # the same rule as score_external.py, so the shares must agree
        for kind, clips in kinds.items():
            if abs(d[kind] / len(clips) - report["share_flagged"][d["key"]][kind]) > 1e-9:
                raise ValueError(f"{d['key']} {kind}: counts don't match the report's share")
    by_name: dict[str, list] = {}
    for clip in kinds["generated"]:
        by_name.setdefault(outside_generator(clip["clip"]), []).append(clip)
    generators = [{"name": name, "n": len(clips), "called": {key: called(clips, key) for key in DETECTORS}}
                  for name, clips in sorted(by_name.items())]
    return {"frozen": report["frozen"], "skipped": len(report["skipped"]),
            "n": {kind: len(clips) for kind, clips in kinds.items()},
            "q1_pass": {kind: sum(bool(c["q1_pass"]) for c in clips) for kind, clips in kinds.items()},
            "detectors": detectors, "generators": generators}


def main() -> None:
    report = json.loads((ROOT / "results/part2/test_report.json").read_text())
    c40 = json.loads((ROOT / "results/part2_c40/test_report.json").read_text())

    detectors = []
    for key, label in DETECTORS.items():
        d, d40 = report["detectors"][key], c40["detectors"][key]
        row = {"key": key, "label": label}
        for name, short in SETS.items():
            row[short] = {"auc": rounded(d[name]["mean_auc"]), "auc_95": rounded(d[name]["mean_auc_95"]),
                          "balanced_accuracy": rounded(d[name]["mean_balanced_accuracy"])}
        flagged = d["DFD reals flagged"]
        row["dfd_reals_flagged"] = {"share": rounded(flagged["share_flagged"]), "share_95": rounded(flagged["share_95"]),
                                    "n": flagged["n"]}
        row["crf40"] = {"development": rounded(d40["development generators"]["mean_auc"]),
                        "held_out": rounded(d40["held-out generators"]["mean_auc"])}
        detectors.append(row)

    c23, c40v = q5_verdicts(report["paired"]["Q5"]), q5_verdicts(c40["paired"]["Q5"])
    rhythm = {(c["mode"], c["generator"]): c for name in SETS
              if name != "DFD" for c in report["detectors"]["rhythm"][name]["combinations"]}
    generators = []
    for (mode, gen), verdict in sorted(c23.items(), key=lambda kv: (list(NAMES).index(kv[0][1]), kv[0][0])):
        r = rhythm.get((mode, gen))
        generators.append({"name": NAMES[gen], "mode": mode, "held_out": gen in HELD_OUT, "beat": verdict,
                           "beat_crf40": c40v.get((mode, gen)),
                           "rhythm_auc": rounded(r["auc"]) if r else None,
                           "rhythm_auc_95": rounded(r["auc_95"]) if r else None,
                           "q1_pass_generated": rounded(report["q1_pass_rates"]["generated"][f"{mode} {gen}"])})

    data = {"part1": PART1,
            "part2": {"frozen": report["frozen"]["frozen"], "scored": report["scored"],
                      "sets": {SETS[k]: v for k, v in report["n"].items()},
                      "q1_pass_real": rounded(sorted(report["q1_pass_rates"]["real"].values())),
                      "detectors": detectors, "generators": generators},
            "external": outside_check(ROOT / "results/part2/external_report.json")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    passed = [f"{g['mode']} {g['name']}" for g in generators if g["beat"] == "pass"]
    passed40 = [f"{g['mode']} {g['name']}" for g in generators if g["beat_crf40"] == "pass"]
    print(f"Saved {OUT.relative_to(ROOT)}: beat in {len(passed)} of {len(generators)} at CRF 23, {len(passed40)} at CRF 40")
    print("  CRF 23:", ", ".join(passed))
    print("  CRF 40:", ", ".join(passed40))
    print("  fails:", {f"{g['mode']} {g['name']}": g["beat"] for g in generators if g["beat"] != "pass"})
    outside = data["external"]
    if outside is None:
        print("Outside check: not scored yet")
        return
    n = outside["n"]
    print(f"Outside check: {n['generated']} AI clips, {n['real']} real, {outside['skipped']} skipped")
    for d in outside["detectors"]:
        print(f"  {d['label']:14s} called AI: {d['generated']}/{n['generated']} AI, {d['real']}/{n['real']} real")


if __name__ == "__main__":
    sys.exit(main())
