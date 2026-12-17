import numpy as np
import pandas as pd

from evaluate import benjamini_hochberg
from extract_features import _groups
from rppg.features import video_features
from rppg.video import REGIONS, Traces

FPS = 30.0


def make_traces(cheek_scale=1.0, cheek_flicker=0.0, seconds=20.0, seed=0):
    """Synthetic traces where every region carries the same 72 bpm pulse."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FPS)) / FPS
    base = np.array([150.0, 110.0, 90.0])
    pulse = np.sin(2 * np.pi * 1.2 * t)[:, None] * np.array([0.33, 0.77, 0.53]) * 0.004
    rgb = {}
    for name in REGIONS:
        scale = cheek_scale if "cheek" in name else 1.0
        trace = base * (1 + scale * pulse) + rng.normal(0, 0.05, (len(t), 3))
        if "cheek" in name and cheek_flicker:
            trace += rng.normal(0, cheek_flicker, (len(t), 3))
        rgb[name] = trace
    rgb["combined"] = np.mean([rgb[n] for n in REGIONS], axis=0)
    boxes = np.tile([100.0, 100.0, 200.0, 200.0], (len(t), 1))
    return Traces(fps=FPS, rgb=rgb, boxes=boxes, n_frames=len(t), n_missed=0)


def test_regions_agree_when_driven_by_one_heartbeat():
    f = video_features(make_traces())
    assert abs(f["bpm"] - 72) < 2
    assert f["bpm_spread"] < 2
    assert f["corr_fh_cheeks"] > 0.9 and f["coh_fh_cheeks"] > 0.8
    assert 0.8 < f["amp_ratio_fh_cheeks"] < 1.25


def test_weaker_cheek_pulse_raises_forehead_cheek_ratio():
    assert video_features(make_traces(cheek_scale=0.5))["amp_ratio_fh_cheeks"] > 1.4


def test_flicker_detects_high_frequency_noise():
    clean = video_features(make_traces())["flicker_lc"]
    noisy = video_features(make_traces(cheek_flicker=0.5))["flicker_lc"]
    assert noisy > 2 * clean


def test_crop_limits_duration():
    assert abs(video_features(make_traces(seconds=20), seconds=10)["seconds"] - 10) < 0.1


def test_benjamini_hochberg():
    q = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.005]))
    assert np.allclose(q, [0.02, 0.04, 0.04, 0.02])


def test_fakes_share_a_group_with_their_source_videos():
    df = pd.DataFrame({"video": ["000", "001", "002", "000_001", "001_000", "002_003", "003"]})
    g = _groups(df)
    assert len({g[0], g[1], g[3], g[4]}) == 1
    assert g[2] == g[5] == g[6] and g[2] != g[0]
