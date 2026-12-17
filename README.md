# rPPG Deepfake Detector

Detecting deepfake face videos with **remote photoplethysmography (rPPG)**: the faint skin-color changes caused by blood flow with every heartbeat, invisible to the eye but recoverable from ordinary video.

Early physiological detectors (FakeCatcher, DeepFakesON-Phys) relied on fakes having no pulse. Seibold et al. (2025) showed that high-quality deepfakes can *inherit* a realistic pulse from their driving video, so "is there a heartbeat?" is no longer enough. This project asks a harder question: **does the color signal behave the same way across the whole face?** A manipulation edits part of the face. The part it leaves alone, here the forehead, is a built-in reference for the part it changed.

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

## Results

FaceForensics++ (c23). The **development set** is 50 source pairs: 100 real videos plus the 100 Deepfakes and 100 NeuralTextures fakes made from them. Every video is cropped to its first 10 seconds so clip length can't act as a cue (NeuralTextures clips are shorter on average). Every design choice was made on this set. A separate set of new pairs is held out for one final test.

**1. "Fakes have no heartbeat" doesn't hold.** Whole-face pulse SNR, the cue early physiological detectors relied on, is close to chance (AUC 0.50–0.56). This is consistent with Seibold et al. (2025).

**2. The signal changes where the fake was generated, and nowhere else.** Comparing each fake with the real video it was made from:
- **NeuralTextures** re-renders the lower face. Relative to the same face's forehead, the **cheek pulse is 23% weaker** (median; weaker in 83 of 100 pairs, p ≈ 10⁻¹³). The forehead pulse itself doesn't change (p = 0.41).
- **Deepfakes** swap the inner face. Relative to the forehead, **cheek color noise above 4 Hz is 4.4× higher** (median; higher in 90 of 100 pairs, p ≈ 10⁻¹⁶). Forehead color noise doesn't change (p = 0.83).

Each fake is compared with its own source video, and the untouched forehead acts as a control, so these differences come from the manipulation itself, not from the person, the camera or where the video came from.

![Paired comparison of each fake with its own source video](figures/paired_c23.png)

**3. Detector, cross-validated on the development pairs.** Folds are disjoint by source pair, so a real video and every fake made from it are always on the same side. The split is repeated 10 times. The model averages a logistic regression and a random forest (194 features).

| AUC (balanced accuracy) | global SNR | pulse | color noise | pulse + color noise | shuffled labels |
|---|---|---|---|---|---|
| real vs Deepfakes | 0.56 | 0.73 | 0.91 | **0.91** (81%) | 0.50 |
| real vs NeuralTextures | 0.50 | 0.73 | 0.75 | **0.78** (70%) | 0.48 |
| real vs both | 0.53 | 0.63 | 0.78 | **0.79** (70%) | 0.50 |

Most of the Deepfakes signal is color noise, not pulse. This matches Harraq & Aldwairi (2026), who found that rPPG-style detectors mostly pick up frame-to-frame color flicker from face synthesis. NeuralTextures is where pulse features carry real weight.

These numbers guided the design, so they are optimistic. An earlier version (face-box regions, detector on every third frame, logistic regression) scored 0.68, 0.61 and 0.61.

![ROC curves](figures/roc_c23.png)

**4. Held-out test.** *Pending.* The method above is frozen as of this commit, and so is how it will be scored. The test set is 100 new source pairs (600 videos) that played no part in development. Two estimates, both fixed in advance:
- **Headline:** an 80/20 split rotated over all 150 pairs (5 source-disjoint folds), counting only the predictions on new pairs. Each model trains on about 80% of the 900 videos, close to a final model trained on all of them.
- **Strict check:** fit on the 50 development pairs only, then score each new video once.

The two paired findings are also re-tested on the new pairs.

**Limitations.**
- One compression level (c23) and two manipulation methods from 2019. Newer generators, such as diffusion-based ones, aren't tested.
- YouTube talking-head videos, with a lot of head and mouth motion.
- Color noise is a synthesis artifact, not physiology. A generator with temporally smooth output could remove it. It may also include tiny frame-to-frame jitter in the landmarks of a synthesized face, which moves the regions.
- The NeuralTextures effect could be lost pulse or the renderer smoothing skin color over time. Both come from the manipulation, but this analysis can't separate them.

## Project structure

```
rppg/
  methods.py         GREEN, CHROM and POS
  dsp.py             filtering, heart-rate/SNR estimation, artifact detection, windowed estimates
  video.py           face-box tracking and per-region color extraction (files or live webcam)
  landmarks.py       YuNet landmark tracking and landmark-placed skin regions
  features.py        per-video pulse and color-noise features, absolute and relative to the forehead
extract_pulse.py     heart rate, plots and signal CSV for one video
extract_features.py  features for a whole FaceForensics++ download (parallel, cached)
evaluate.py          paired tests, cross-validated detector, held-out test and figures
splits/              the development pairs (everything else is held out)
tests/               unit tests on synthetic signals with known answers
figures/             result figures
models/              OpenCV Haar and YuNet face detectors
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

## Status

- [x] Pulse extraction with GREEN, CHROM and POS
- [x] Jitter-suppressing face tracking, artifact detection for single videos
- [x] Unit tests on synthetic signals
- [x] Paired analysis and detector with source-disjoint splits
- [x] Landmark-placed regions and forehead-relative features
- [ ] Held-out test on new source pairs (protocol fixed, running)
- [ ] Validate against a reference heart rate (smartwatch)
- [ ] Robustness to compression (c23 vs. c40)
- [ ] Web demo

## Data and models

[FaceForensics++](https://github.com/ondyari/FaceForensics) (Rössler et al., ICCV 2019), used under its non-commercial research terms. Videos are not redistributed here. After your access request is approved, `bash download_subset.sh` downloads the development pairs (100 real, 100 Deepfakes and 100 NeuralTextures videos, c23). `bash download_subset.sh 300` adds the held-out pairs, skipping files you already have.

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

```bibtex
@inproceedings{roessler2019faceforensicspp,
  author    = {Andreas R\"ossler and Davide Cozzolino and Luisa Verdoliva and Christian Riess and Justus Thies and Matthias Nie{\ss}ner},
  title     = {Face{F}orensics++: Learning to Detect Manipulated Facial Images},
  booktitle = {International Conference on Computer Vision (ICCV)},
  year      = {2019}
}
```
