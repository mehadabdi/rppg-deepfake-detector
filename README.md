# rPPG Deepfake Detector

Detecting deepfake face videos with **remote photoplethysmography (rPPG)**: the faint skin-color changes caused by blood flow with every heartbeat, invisible to the eye but recoverable from ordinary video.

Early physiological detectors (FakeCatcher, DeepFakesON-Phys) relied on fakes having no pulse. Seibold et al. (2025) showed that high-quality deepfakes can *inherit* a realistic pulse from their driving video, so "is there a heartbeat?" is no longer enough. This project asks a harder question: **does the color signal behave the same way across the whole face?** A manipulation edits part of the face. The part it leaves alone, here the forehead, is a built-in reference for the part it changed.

[Part 1](#part-1-results-face-swaps-and-reenactment) tests this on face swaps and reenactment from FaceForensics++. [Part 2](#part-2-results-fully-generated-video) moves to video that's generated from scratch, with no real face underneath, under a protocol fixed before any of its data was downloaded. There the heartbeat stops being a useful cue, and the thing that gives the video away is a timing beat left by the generator. A detector built on that beat caught 93 of 127 clips from Sora and five other commercial generators it had never seen, and wrongly flagged 10 of 31 real videos.

## How it works

```
video ─► face landmarks ─► mean RGB per skin region ─► rPPG (POS) ─► per-region features ─► classifier
         (YuNet, every     (forehead, cheeks, upper      band-pass     pulse strength and          (logistic regression
          frame)            lip, mouth corners, chin)    0.7–4 Hz      agreement, color noise      + random forest)
                                                                       > 4 Hz, each vs forehead
```

- **Face landmarks.** YuNet (OpenCV's face detector) finds the eyes, nose tip and mouth corners in every frame. Seven skin regions are placed relative to them, plus pooled upper-face and lower-face regions. A smoothing tracker holds the regions still through small detector jitter and follows real head movement quickly. Running the detector on every frame matters: when regions jump every few frames, they add noise in the same frequency range the color-noise features measure.
- **rPPG methods.** Three standard algorithms for turning skin color into a pulse signal: GREEN (Verkruysse et al., 2008), CHROM (de Haan & Jeanne, 2013) and POS (Wang et al., 2017). The detector uses POS.
- **Features.** Two families, measured per region and again relative to the same face's forehead:
  - *pulse*: amplitude and SNR of the pulse, and how well regions agree (correlation and coherence near the heart rate)
  - *color noise*: color change above the pulse band (> 4 Hz), per color channel and frequency band, and frame-to-frame jitter
- **Heart rate and SNR.** The heart rate is the strongest spectral peak in the 42–240 bpm band. SNR measures how much power sits at that peak and its harmonic compared to the rest of the band.
- **Artifact handling** (single-video tool). Camera auto-exposure jumps and head movement corrupt a few seconds at a time. These stretches are detected and excluded, and heart rate is estimated as the median over clean 10-second windows.

## Part 1 results: face swaps and reenactment

FaceForensics++ (c23), 150 source pairs: 300 real videos plus the 300 Deepfakes and 300 NeuralTextures fakes made from them. Every video is cropped to its first 10 seconds so clip length can't act as a cue (NeuralTextures clips are shorter on average). Every design choice was made on 50 **development** pairs. The other 100 pairs (600 videos) were processed only after the method, and how it would be scored, were fixed in commit `3439afd`. They were then tested once.

**Held-out test: 600 videos never used in development**

| | AUC | balanced accuracy |
|---|---|---|
| real vs Deepfakes | 0.93 [0.91, 0.95] | **85%** [81, 88] |
| real vs NeuralTextures | 0.84 [0.81, 0.87] | **78%** [75, 82] |
| real vs both | 0.84 [0.82, 0.87] | **76%** [72, 78] |

The headline estimate, chosen before testing, rotates an 80/20 split over all 150 pairs (5 source-disjoint folds) and counts only predictions on the new pairs, so each model trains on about 720 videos. Brackets are 95% intervals from resampling whole pairs. A stricter check fits only on the 300 development videos and scores each new video once. It gives 81%, 73% and 73% (AUC 0.91, 0.79, 0.81), in line with the development estimates, so the design choices didn't overfit the development set. The gap between the two shows that more training data still helps.

![ROC curves on the held-out pairs](figures/roc_c23.png)

**1. "Fakes have no heartbeat" doesn't hold.** Whole-face pulse SNR, the cue early physiological detectors relied on, is close to chance (AUC 0.50–0.56 on the development pairs). This is consistent with Seibold et al. (2025).

**2. The signal changes where the fake was generated, and nowhere else.** Each fake is compared with the real video it was made from, on the 100 held-out pairs:
- **NeuralTextures** re-renders the lower face. Relative to the same face's forehead, the **cheek pulse is 25% weaker** (median; weaker in 83% of 200 fakes, p < 10⁻²²). The forehead pulse itself doesn't change (p = 0.73).
- **Deepfakes** swap the inner face. Relative to the forehead, **cheek color noise above 4 Hz is 3.8× higher** (median; higher in 92% of 200 fakes, p < 10⁻³¹). Forehead color noise doesn't change (p = 0.25).

Both effects were found on the development pairs first (23% weaker in 83%; 4.4× higher in 90%), and these tests were fixed before the held-out videos were processed. The untouched forehead acts as a control, so the differences come from the manipulation itself, not from the person, the camera or where the video came from.

![Paired comparison of each fake with its own source video, held-out pairs](figures/paired_c23.png)

**3. What the detector relies on.** Cross-validated on the development pairs, with folds disjoint by source pair and 10 repeats. The model averages a logistic regression and a random forest over 194 features.

| AUC (balanced accuracy) | global SNR | pulse | color noise | pulse + color noise | shuffled labels |
|---|---|---|---|---|---|
| real vs Deepfakes | 0.56 | 0.73 | 0.91 | **0.91** (81%) | 0.50 |
| real vs NeuralTextures | 0.50 | 0.73 | 0.75 | **0.78** (70%) | 0.48 |
| real vs both | 0.53 | 0.63 | 0.78 | **0.79** (70%) | 0.50 |

Most of the Deepfakes signal is color noise, not pulse. This matches Harraq & Aldwairi (2026), who found that rPPG-style detectors mostly pick up frame-to-frame color flicker from face synthesis. NeuralTextures is where pulse features carry real weight. An earlier version (face-box regions, detector on every third frame, logistic regression only) scored 0.68, 0.61 and 0.61.

**Limitations.**
- One dataset, one compression level (c23) and two manipulation methods from 2019. The held-out pairs come from the same dataset as the development pairs. Other datasets and newer generators, such as diffusion-based ones, aren't tested.
- YouTube talking-head videos, with a lot of head and mouth motion.
- Color noise is a synthesis artifact, not physiology. A generator with temporally smooth output could remove it. It may also include tiny frame-to-frame jitter in the landmarks of a synthesized face, which moves the regions.
- The NeuralTextures effect could be lost pulse or the renderer smoothing skin color over time. Both come from the manipulation, but this analysis can't separate them.

## Part 2 results: fully generated video

Part 1's effects need a real video underneath: the fake edits part of the face, and the forehead keeps the real person's pulse. Text-to-video (T2V) and image-to-video (I2V) models generate every frame, so there's no source pulse to inherit and no untouched region to compare against. Part 2 asks what's left to detect. Its [protocol](docs/part2-protocol.md) was fixed on 17 December 2026, before any video was downloaded. Every later change is dated under Deviations, each written before the analysis it affected. Everything fitted on training data was frozen at tag `part2-frozen` before a single test clip was processed, and the test set was scored once.

**Data.** [SynthForensics](https://huggingface.co/datasets/SynthForensics/SynthForensics) clips from eight open generators: CogVideoX, Wan2.1, SkyReels-V2, MAGI-1, Helios, Self-Forcing, LTX-2.3 and daVinci-MagiHuman. All but Self-Forcing come in T2V and I2V versions, for 15 generator–mode combinations. Each clip is made from one FaceForensics++ or DFD source video and compared with that source's original. LTX-2.3 and daVinci-MagiHuman, both from 2026, are held out: never used for training, tuning, thresholds or calibration. Every clip is cut to its first 4.0 s, and real clips are matched to each generator's frame rate by dropping frames, never by interpolating.

| test set | pairs | real clips |
|---|---|---|
| 6 development generators, FF++ test sources | 928 | 281 |
| 2 held-out generators, FF++ test sources | 300 | 75 |
| DFD-derived clips against DFD originals | 600 | 198 |

**Questions.** Q1–Q3 measure the heartbeat signal on the face: is there a pulse, does it behave like blood flow, and is there extra color flicker above the pulse band. Q4 trains detectors on the six development generators and tests them on everything new. Q5, added on 18 December after the first development results and before any test clip was processed, asks whether a video carries the fixed beat of a generator's decoder. Most open models decode frames in groups, usually of 4 (LTX-2.3 uses 8), and frame-to-frame sharpness and change can repeat with that period.

**Sanity check.** Before the freeze, the pipeline had to find a real pulse on a real camera: one minute of webcam video against a WHOOP strap, passing within 5 BPM. It took three recordings, all reported in the protocol. The first doesn't count: the wall behind the face peaked at the same 63 BPM as the face, so that "pulse" wasn't a pulse, and this recording is why the wall rule exists. The second missed, at 80.4 BPM against 73, with a clean wall. No bug was found: a pulse planted in that recording's face signal was recovered every time down to 0.05% of the green level. The heartbeat was in the raw color, but as a brightness change about equal in red, green and blue, which POS removes by design. The third passed, 73.8 BPM against 75, but narrowly: a peak at 52 BPM was 99% as tall, and only 1 of 15 four-second windows came within 5 BPM. On a laptop webcam, this pipeline finds a pulse over a full minute, only just, and not in 4 seconds.

![AUC of each frozen detector on the three test sets](figures/part2_detectors.png)

**1. In 4-second clips, a generated face has a "pulse" as often as a real one.** The threshold for a detectable pulse was set on real training clips so that about 90% of real clips pass. On the test set, 89–92% of real clips passed, and 83–92% of generated clips, depending on the generator. Compared with their own sources, generated clips didn't differ in pulse SNR or peak ratio for any of the 15 combinations. The blood-flow checks (Q2) found 1 difference in 75 tests. Flicker above the pulse band (Q3) was higher on generated faces for 5 of 13 combinations, but it separates the two sets of real videos (FF++ against DFD) even better, with an AUC of 0.82 at 24 fps, so it mostly tracks where a video came from. Only 8 of 131 face measures separated real from generated clearly better than the same measure on the background (95% interval above zero). Averaging real frames instead of dropping them made 8 more Q2–Q3 tests significant, which the protocol expected because averaging lowers the real clips' noise. Adjusting for face size changed none.

**2. The rhythm is the only signal that holds up on anything new.**

| AUC (balanced accuracy) | development generators | held-out generators | DFD | DFD reals flagged | CRF 40: development / held-out |
|---|---|---|---|---|---|
| face (Q1–Q3 measures) | 0.64 (55%) | 0.49 (46%) | 0.52 (50%) | 85% | 0.69 / 0.59 |
| background | 0.65 (59%) | 0.40 (46%) | 0.57 (54%) | 73% | 0.63 / 0.40 |
| format only | 0.94 (92%) | 0.26 (60%) | 0.83 (79%) | 12% | 0.94 / 0.26 |
| CLIP | 0.99 (94%) | 0.95 (89%) | 0.75 (58%) | 80% | 0.90 / 0.48 |
| **rhythm (Q5)** | **0.79 (71%)** | **0.64 (61%)** | **0.82 (71%)** | **33%** | **0.77 / 0.72** |
| face + rhythm | 0.82 (72%) | 0.65 (61%) | 0.74 (60%) | 62% | 0.82 / 0.73 |

AUCs are averaged over generator–mode combinations, each generated set against the real clips matched to its frame rate. Intervals come from resampling source videos. For the rhythm detector they are [0.75, 0.83], [0.57, 0.72] and [0.79, 0.84], and it flagged 33% [26, 41] of the DFD real videos. Every detector, retrained 10 times on shuffled labels, scored 0.48–0.52.

- **Face.** It falls to chance on the new generators and the new real videos, and the background detector matches it on the development generators. Whatever it learned there isn't a heartbeat.
- **Format only** (resolution, face size, brightness, head motion). It drops from 0.94 to 0.26, below chance, because those traits flip between the old and new generators.
- **CLIP.** It looks best, but it flags 80% of the new real videos as generated, and it tells FF++ originals from DFD originals with an AUC of 0.96–0.97. It mostly learned which dataset a video came from. At CRF 40 it falls to 0.48 on the held-out generators.
- **Rhythm.** It stays above chance in every test, as does face + rhythm, which leans on it. It can't tell the two sets of real videos apart (0.52–0.57), and it flags the fewest new real videos of any detector except format only. Its scores are modest.
- **Face + rhythm.** Adding the face measures gains about 0.03 on the development generators and nothing on the held-out ones, and it flags nearly twice as many new real videos.

**3. A beat tied to the generator (Q5).** The protocol counts a beat only if it (a) separates generated from real clips at the matched frame rate, (b) disappears when the frames are shuffled, (c) survives re-encoding both clips with the same command, and (d) still separates once H.264's own frame types are accounted for. The primary measures are frame-to-frame sharpness and change, folded at periods of 4 and 8 frames.

| | I2V | T2V |
|---|---|---|
| CogVideoX | fails (d) | ✓ |
| Wan2.1 | fails (d) | fails (d) |
| SkyReels-V2 | fails (d) | ✓ |
| MAGI-1 | ✓, also at CRF 40 | ✓, also at CRF 40 |
| Helios | ✓ | fails (d) |
| Self-Forcing | | fails (d) |
| LTX-2.3 (held out) | ✓, also at CRF 40 | fails (d) |
| daVinci-MagiHuman (held out) | ✓, also at CRF 40 | fails (d) |

The beat passes all four checks for 7 of 15 combinations at CRF 23, including both held-out generators in I2V, and for 4 at CRF 40. Every combination that fails gets through (a)–(c) on at least one measure and then fails (d), so for those the beat can't be told apart from H.264's own pattern of frame types. That check can confirm a beat but not rule one out: at period 4, clips whose frame types repeat exactly every 4 frames carry no information and are left out, which leaves few clips for some combinations (10 of 66 for T2V Self-Forcing, 15 of 75 for T2V MAGI-1). Adjusting for face size removes daVinci-MagiHuman's beat, so its I2V result holds only without that adjustment. Unpaired comparisons, all 140 generated clips of a combination against every frame-rate-matched real clip, show the same difference in frame-to-frame change for 12 of 15 combinations, all but CogVideoX in both modes and T2V Helios. An exploratory 24-frame period (MAGI-1 generates in 24-frame chunks) shows up for MAGI-1 but also for several generators without such chunks, so it isn't specific.

This is a generator-associated temporal signature: a periodic pattern in frame-to-frame change that survives shuffling, re-encoding and the frame-type control. It fits how these models decode video in groups of frames, but this analysis doesn't show where in the generator it comes from.

**4. Commercial generators (external check).** Scored once, after the test, with everything still frozen: 127 clips from Sora, Kling, Luma, Pika, PixVerse and Runway from the Netherlands Forensic Institute's [synthetic portrait videos](https://huggingface.co/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos), and 31 real clips from Pexels, chosen by the rules dated 20 December under the protocol's Deviations and listed in [docs/external-real-clips.csv](docs/external-real-clips.csv). None of these generators were used in training. Each clip was cut to its first 4.0 s and read at the closest training frame rate, as in the test. No clip was skipped.

| called AI | AI clips (of 127) | real clips (of 31) |
|---|---|---|
| face | 110 (87%) | 27 (87%) |
| background | 87 (69%) | 21 (68%) |
| format only | 8 (6%) | 3 (10%) |
| CLIP | 126 (99%) | 27 (87%) |
| **rhythm** | **93 (73%)** | **10 (32%)** |
| face + rhythm | 111 (87%) | 13 (42%) |

The rhythm detector caught 20 of 20 Pika clips, 18 of 20 Runway, 23 of 26 Sora, 16 of 20 PixVerse, 8 of 20 Kling and 8 of 21 Luma. The pulse check (Q1) passed 115 of 127 AI clips and 30 of 31 real ones.

The test set's pattern holds. The face detector called real and AI clips AI at the same rate, and CLIP called nearly everything AI. Only the rhythm detector separated them, and its rate on real clips (32%) is close to the 33% of DFD reals it flagged. On Kling and Luma it did little better than on real clips. Two descriptive checks outside the protocol: 9 of the 10 real clips it flagged were uploaded before 2022, so they aren't AI clips that got past the selection, and the gap holds within frame rate (54 of 81 AI clips and 7 of 20 real ones read at 24–25 fps, 39 of 46 and 3 of 11 at 15 fps). With 158 clips this is a demonstration, not a benchmark.

**What it means.** In 4-second clips of fully generated faces, the heartbeat isn't a usable cue: generated faces carry a "pulse" as strong as real ones, and a camera barely finds a real pulse in that time anyway. What separated generated from real video was timing in the generator's output, not physiology. It isn't universal, holding for 7 of 15 combinations and 4 after heavy compression, and its scores are modest. But it was the only signal here that carried over to new generators and new real videos, and the only one that told commercial generators' clips from real ones in the external check.

**Limitations.**
- 4 s clips give a frequency resolution of about 0.25 Hz (15 BPM), so heart-rate agreement between regions is coarse. Coherence comes from three overlapping 2-second segments, which biases it upward, so it's descriptive only.
- Frame-rate matching compares each generator with a different set of real sources. The 24–25 fps generators kept the 75 sources filmed at 25 fps (median 640×480, smaller faces, lower bitrate than the dropped ones), the 16 fps generators kept the 66 filmed at 30 fps, and CogVideoX, at 8 fps, kept all 140. Paired tests compare each clip with its own source, and the unpaired results are a sensitivity check, not a fix.
- A T2V clip shares only a caption with its source, so pairing controls less for T2V than for I2V.
- FF++ originals were compressed by YouTube and again by FF++, while generated clips were compressed once. The CRF 40 rerun and DFD limit this difference but can't remove it.
- CLIP is an appearance baseline here: 8 frames averaged, with no timing information.
- Open generators only, apart from the external check. That check has 158 clips, and its real side is Pexels stock footage, not the consented phone videos the protocol planned (see the protocol's Deviations). Re-encoding by social platforms could erase the beat.
- The WHOOP check is one person on one webcam.

## Project structure

```
rppg/
  methods.py         GREEN, CHROM and POS
  dsp.py             filtering, heart-rate/SNR estimation, artifact detection, windowed estimates
  video.py           face-box tracking and per-region color extraction (files or live webcam)
  landmarks.py       YuNet landmark tracking and landmark-placed skin regions
  features.py        per-video pulse and color-noise features, absolute and relative to the forehead
  clips.py           Part 2: color traces for 4 s clips at a matched frame rate, plus background patches
  part2.py           Part 2: the Q1-Q3 measures
  rhythm.py          Part 2: frame sharpness and change, rhythm scores, re-encoding and frame types (Q5)
  clip_reference.py  Part 2: face crops and frozen CLIP embeddings
extract_pulse.py     heart rate, plots and signal CSV for one video
extract_features.py  features for a whole FaceForensics++ download (parallel, cached)
evaluate.py          paired tests, cross-validated detector, held-out test and figures
make_part2_splits.py seeded Part 2 clip lists
download_*.py        FF++ and DFD originals, SynthForensics clips, the NFI portrait videos
extract_part2.py     Part 2 color traces and measures (also extract_rhythm.py, extract_clip.py)
analyze_part2.py     Part 2 development analysis (also analyze_rhythm.py for Q5)
whoop_check.py       the sanity check against a WHOOP heart rate
part2_final.py       freezes everything fitted on train, then scores the test set once
score_external.py    the external check, with the frozen detectors
plot_part2.py        the Part 2 figure
docs/                the Part 2 protocol, with its deviations
splits/              development pairs (Part 1) and clip lists (Part 2)
frozen/, models/     the frozen Part 2 manifest and detectors; YuNet and Haar face detectors
tests/               unit tests on synthetic signals with known answers
figures/             result figures
web/                 the website at pulsechecks.app: live webcam demo, real-or-AI game and results
```

## Usage

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt

python extract_pulse.py me_test.mov --true-bpm 76 --show   # video file, compared to a reference
python extract_pulse.py 0 --seconds 60 --show               # live webcam, no compression step
python extract_pulse.py video.mp4 --method chrom             # pick a method (pos, chrom, green)
pytest                                                        # run the tests
```

Each run prints per-region estimates and saves `results/<name>_pulse.png` (pulse signals, spectra, heart rate over time) and `results/<name>_signals.csv`.

Reproduce the results (after downloading FaceForensics++, see below):

```bash
python extract_features.py data    # landmark regions, first 10 s; caches color traces in cache/
python evaluate.py results/features_c23_landmarks.csv --cache cache/c23_landmarks --dev-pairs splits/dev_pairs.txt
```

Part 2, in the protocol's order (SynthForensics is gated: accept its terms on Hugging Face first):

```bash
pip install -r requirements.txt -r requirements-clip.txt
python download_synthforensics.py                       # split files and metadata, no video
python make_part2_splits.py dfd                          # the seeded lists are already in splits/
python download_reals.py && python make_part2_splits.py clips
python download_synthforensics.py videos
python extract_part2.py && python extract_rhythm.py && python extract_clip.py   # train and val
python analyze_part2.py && python analyze_rhythm.py                             # development
python whoop_check.py my_minute.mov --whoop 75                                  # sanity check
python part2_final.py freeze                                                    # once
for c in c23 c40; do                                                            # test, once
  s="test dfd"; [ $c = c40 ] && s="test"
  for x in extract_part2 extract_rhythm extract_clip; do python $x.py --splits $s --frozen --compression $c; done
done
python part2_final.py score && python part2_final.py score --compression c40
python plot_part2.py
python download_nfi.py && python score_external.py                             # external check, once
```

## Status

- [x] Pulse extraction with GREEN, CHROM and POS
- [x] Jitter-suppressing face tracking, artifact detection for single videos
- [x] Unit tests on synthetic signals
- [x] Paired analysis and detector with source-disjoint splits
- [x] Landmark-placed regions and forehead-relative features
- [x] Held-out test on new source pairs
- [x] Validate against a reference heart rate (WHOOP, one minute of webcam video; passed narrowly on the second valid recording)
- [x] Part 2: fully generated video (SynthForensics), under a [protocol](docs/part2-protocol.md) fixed before any data was downloaded, frozen at tag `part2-frozen` and scored once
- [x] Robustness to compression (Part 2 rerun at CRF 40)
- [x] External check: six commercial generators (NFI portrait videos) and real clips from Pexels, scored once
- [ ] Web demo

## Data and models

[FaceForensics++](https://github.com/ondyari/FaceForensics) (Rössler et al., ICCV 2019), used under its non-commercial research terms. Videos are not redistributed here. After your access request is approved, save the download script you're sent as `download.py`; then `bash download_subset.sh` downloads the development pairs (100 real, 100 Deepfakes and 100 NeuralTextures videos, c23). `bash download_subset.sh 300` adds the held-out pairs, skipping files you already have.

Part 2 uses [SynthForensics](https://huggingface.co/datasets/SynthForensics/SynthForensics) (CC BY-NC 4.0, gated), the FaceForensics++ originals and the DFD originals (downloaded with the FaceForensics++ script), all for non-commercial research under their terms. No video or frame from them is committed or shown, and the Part 2 figure shows aggregate numbers only. The frozen detectors in `models/part2/` were trained on measurements from these datasets, so they carry the same non-commercial terms. The external check uses the Netherlands Forensic Institute's [synthetic portrait videos](https://huggingface.co/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos) (CC BY-SA 4.0) and real clips from [Pexels](https://www.pexels.com/license/), listed by Pexels number in `docs/external-real-clips.csv`. The clips themselves aren't committed. CLIP runs through [open_clip](https://github.com/mlfoundations/open_clip) with OpenAI's ViT-B/32 weights.

`models/face_detection_yunet_2023mar.onnx` is YuNet from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo) (MIT License). `models/haarcascade_frontalface_default.xml` is OpenCV's Haar cascade, bundled because recent OpenCV wheels no longer include it.

## References

- Wang, den Brinker, Stuijk & de Haan. *Algorithmic principles of remote PPG.* IEEE TBME, 2017. (POS)
- de Haan & Jeanne. *Robust pulse rate from chrominance-based rPPG.* IEEE TBME, 2013. (CHROM)
- Verkruysse, Svaasand & Nelson. *Remote plethysmographic imaging using ambient light.* Optics Express, 2008. (GREEN)
- Rössler et al. *FaceForensics++: Learning to detect manipulated facial images.* ICCV, 2019.
- Seibold et al. *High-quality deepfakes have a heart!* Frontiers in Imaging, 2025.
- Netherlands Forensic Institute. *Do deepfakes have a heartbeat?* Forensic Science International: Reports, 2026.
- Harraq & Aldwairi. *Pulse or Provenance? What rPPG-Based Deepfake Detectors Learn.* arXiv:2611.13992, 2026.
- Wu, Peng & Yu. *YuNet: A tiny millisecond-level face detector.* Machine Intelligence Research, 2023.
- SynthForensics. NeurIPS, 2026. [huggingface.co/datasets/SynthForensics/SynthForensics](https://huggingface.co/datasets/SynthForensics/SynthForensics)
- *VAE Rhythm: Temporal Decoding Traces for AI-Generated Video Detection.* arXiv:2611.21114, 2026.
- *The Rhythm of Generated Video: Latent Chunking Leaves Periodic Traces in Compressed Bitstreams.* arXiv:2611.22996, 2026.
- de Haan & van Leest. *Improved motion robustness of remote-PPG by using the blood volume pulse signature.* Physiological Measurement, 2014.
- Radford et al. *Learning transferable visual models from natural language supervision.* ICML, 2021. (CLIP)
- Dufour & Gully. *Contributing data to deepfake detection research.* Google AI Blog, 2019. (DFD)

```bibtex
@inproceedings{roessler2019faceforensicspp,
  author    = {Andreas R\"ossler and Davide Cozzolino and Luisa Verdoliva and Christian Riess and Justus Thies and Matthias Nie{\ss}ner},
  title     = {Face{F}orensics++: Learning to Detect Manipulated Facial Images},
  booktitle = {International Conference on Computer Vision (ICCV)},
  year      = {2019}
}
```
