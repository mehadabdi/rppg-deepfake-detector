import numpy as np
import pandas as pd
import pytest

from evaluate import benjamini_hochberg, dev_mask
from extract_features import _groups
from rppg.features import GLOBAL_SNR, feature_columns, video_features
from rppg.landmarks import LANDMARK_REGIONS, POOLED
from rppg.video import REGIONS, Traces

FPS = 30.0


def make_traces(regions=tuple(REGIONS), cheek_scale=1.0, cheek_noise=0.0, seconds=20.0, seed=0):
    """Synthetic traces where every region carries the same 72 bpm pulse."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FPS)) / FPS
    base = np.array([150.0, 110.0, 90.0])
    pulse = np.sin(2 * np.pi * 1.2 * t)[:, None] * np.array([0.33, 0.77, 0.53]) * 0.004
    rgb = {}
    for name in regions:
        scale = cheek_scale if "cheek" in name else 1.0
        trace = base * (1 + scale * pulse) + rng.normal(0, 0.05, (len(t), 3))
        if "cheek" in name and cheek_noise:
            trace += rng.normal(0, cheek_noise, (len(t), 3))
        rgb[name] = trace
    for pooled, members in POOLED.items():
        if all(m in rgb for m in members):
            rgb[pooled] = np.mean([rgb[m] for m in members], axis=0)
    rgb["combined"] = np.mean([rgb[n] for n in regions], axis=0)
    return Traces(fps=FPS, rgb=rgb, boxes=None, n_frames=len(t), n_missed=0)


def test_regions_agree_when_driven_by_one_heartbeat():
    f = video_features(make_traces())
    assert abs(f["bpm"] - 72) < 2
    assert f["corr_fh_lc"] > 0.9 and f["coh_fh_lc"] > 0.8
    assert abs(f["pulse_amp_cheeks_vs_fh"]) < np.log(1.25)


def test_weaker_cheek_pulse_shows_up_relative_to_forehead():
    f = video_features(make_traces(cheek_scale=0.5))
    assert f["pulse_amp_cheeks_vs_fh"] < np.log(1 / 1.4)


def test_color_noise_found_where_it_was_added():
    clean = video_features(make_traces())
    noisy = video_features(make_traces(cheek_noise=0.5))
    assert noisy["noise_hf_cheeks_vs_fh"] - clean["noise_hf_cheeks_vs_fh"] > np.log(2)
    assert abs(noisy["noise_hf_fh"] - clean["noise_hf_fh"]) < np.log(1.2)


def test_landmark_regions_add_mouth_area_and_lower_face_features():
    f = video_features(make_traces(regions=LANDMARK_REGIONS))
    for name in ["pulse_amp_lf_vs_fh", "pulse_snr_ch_vs_fh", "corr_uf_lf",
                 "noise_b8_g_lf_vs_fh", "noise_wjit_b_cheeks_vs_fh"]:
        assert name in f


def test_every_feature_belongs_to_one_family():
    f = video_features(make_traces(regions=LANDMARK_REGIONS))
    pulse, noise = feature_columns(f, "pulse"), feature_columns(f, "color noise")
    assert not set(pulse) & set(noise)
    rest = set(f) - set(pulse) - set(noise)
    assert rest == set(GLOBAL_SNR) | {"bpm", "seconds"}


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


def test_dev_split_keeps_pairs_together(tmp_path):
    df = pd.DataFrame({"video": ["000", "001", "000_001", "001_000", "002", "003", "002_003"]})
    df["group"] = _groups(df).astype(str)
    pairs = tmp_path / "dev.txt"
    pairs.write_text("# development pairs\n000_001\n")
    assert dev_mask(df, str(pairs)).tolist() == [True] * 4 + [False] * 3
    pairs.write_text("000_002\n")   # splits two pairs apart
    with pytest.raises(ValueError):
        dev_mask(df, str(pairs))
