import csv

import extract_clip
import extract_part2
import extract_rhythm

ROWS = [{"split": "test", "source": "953", "mode": "T2V", "generator": "helios", "real_fps": "25.0",
         "real_step": "1", "clip": "T2V/videos/crf23/helios/953_helios_t2v.mp4"},
        {"split": "test", "source": "953", "mode": "T2V", "generator": "cogvideox", "real_fps": "25.0",
         "real_step": "3", "clip": "T2V/videos/crf23/cogvideox/953_cogvideox_t2v.mp4"}]


def _clip_list(tmp_path, monkeypatch):
    path = tmp_path / "clips.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ROWS[0]))
        writer.writeheader()
        writer.writerows(ROWS)
    monkeypatch.setattr(extract_part2, "CLIP_LIST", path)


def test_the_crf40_rerun_reads_its_own_files_into_its_own_folders(tmp_path, monkeypatch):
    _clip_list(tmp_path, monkeypatch)
    main = {j["name"]: j for j in extract_part2.plan(["test"])}
    c40 = {j["name"]: j for j in extract_part2.plan(["test"], "c40")}
    assert main.keys() == c40.keys() == {"953_helios_t2v", "953_cogvideox_t2v", "953__step1", "953__step3",
                                         "953__step3_avg"}
    assert main["953_helios_t2v"]["path"] == "data/synthforensics/T2V/videos/crf23/helios/953_helios_t2v.mp4"
    assert c40["953_helios_t2v"]["path"] == "data/synthforensics/T2V/videos/crf40/helios/953_helios_t2v.mp4"
    assert c40["953__step1"]["path"] == "data/original_sequences/youtube/c40/videos/953.mp4"
    assert str(extract_part2.cache_path(main["953__step3_avg"])) == "cache/part2/real/953__step3_avg.npz"
    assert str(extract_part2.cache_path(c40["953__step3_avg"])) == "cache/part2_c40/real/953__step3_avg.npz"


def test_rhythm_and_clip_plans_read_each_video_once(tmp_path, monkeypatch):
    _clip_list(tmp_path, monkeypatch)
    rhythm = {j["path"]: j for j in extract_rhythm.plan(["test"], "c40")}
    real = rhythm["data/original_sequences/youtube/c40/videos/953.mp4"]
    assert real["versions"] == {"953__step1": (1, False), "953__step3": (3, False), "953__step3_avg": (3, True)}
    assert str(extract_rhythm.cache_path(real, "953__step3")) == "cache/part2_c40/rhythm/real/953__step3.npz"
    clip = {j["path"]: j for j in extract_clip.plan(["test"])}
    assert clip["data/original_sequences/youtube/c23/videos/953.mp4"]["versions"] == {"953__step1": 1, "953__step3": 3}


def test_runs_that_would_break_the_protocol_are_refused():
    assert extract_part2.check_run(["train", "val"], False, "c23") == ""
    assert "freeze" in extract_part2.check_run(["test"], False, "c23")
    assert "test split only" in extract_part2.check_run(["test", "dfd"], True, "c40")
    assert extract_part2.check_run(["test"], True, "c40") == ""
