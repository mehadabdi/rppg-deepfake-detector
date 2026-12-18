from collections import Counter

import numpy as np
import pytest

from make_part2_splits import CLIP_NAME, GENERATOR_FPS, assign, rate_step


@pytest.mark.parametrize("real, generator, step", [
    (25, 24, 1), (25, 25, 1), (25, 8, 3), (29.97, 8, 4), (29.97, 16, 2), (15, 16, 1),
    (25, 16, None), (29.97, 24, None), (29.97, 25, None),
])
def test_rate_step_keeps_rates_within_ten_percent(real, generator, step):
    assert rate_step(real, generator) == step


def test_clip_names_give_the_source_video():
    assert CLIP_NAME.match("071_ltx_2-3_t2v.mp4")["source"] == "071"
    assert CLIP_NAME.match("01__walk_down_hall_angry_wan2-1_i2v.mp4")["source"] == "01__walk_down_hall_angry"


def test_assign_matches_frame_rates_and_balances_counts():
    combos = [("I2V", "cogvideox"), ("I2V", "helios"), ("T2V", "helios"), ("T2V", "wan2-1")]
    fps = {f"{i:03d}": 25.0 if i % 2 else 29.97 for i in range(60)}
    picked = assign(sorted(fps), fps, combos, 2, np.random.default_rng(0))

    assert all(len(chosen) == 2 for chosen in picked.values())
    assert all(rate_step(fps[s], GENERATOR_FPS[g]) for s, chosen in picked.items() for _, g in chosen)
    counts = Counter(c for chosen in picked.values() for c in chosen)
    assert abs(counts[("I2V", "helios")] - counts[("T2V", "helios")]) <= 1
    assert picked == assign(sorted(fps), fps, combos, 2, np.random.default_rng(0))
