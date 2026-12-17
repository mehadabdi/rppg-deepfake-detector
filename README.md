# rPPG Deepfake Detector

Detecting deepfake face videos with **remote photoplethysmography (rPPG)**: the faint skin-color changes caused by blood flow with every heartbeat, invisible to the eye but recoverable from ordinary video.

Early physiological detectors (FakeCatcher, DeepFakesON-Phys) relied on fakes having no pulse. Seibold et al. (2025) showed that high-quality deepfakes can *inherit* a realistic pulse from their driving video, so "is there a heartbeat?" is no longer enough. This project asks a harder question: **is the pulse physically plausible for that face?** That means looking at how strong it is and whether it shows up consistently across facial regions, the way real blood flow does.

## How it works

```
video ─► face tracking ─► mean RGB per skin region ─► rPPG method ─► band-pass ─► heart rate + signal quality
         (jitter-suppressed)  (forehead, both cheeks)   (POS/CHROM/GREEN)  0.7–4 Hz      (spectral peak, SNR,
                                                                                         artifact-aware windows)
```

- **Face tracking.** Haar detections jitter by a few pixels per frame, which shifts the averaged pixels and adds noise right in the pulse band. The tracker barely moves for small changes and follows quickly for real head movement.
- **rPPG methods.** Three standard algorithms for turning skin color into a pulse signal: GREEN (Verkruysse et al., 2008), CHROM (de Haan & Jeanne, 2013) and POS (Wang et al., 2017).
- **Heart rate and SNR.** The heart rate is the strongest spectral peak in the 42–240 bpm band. SNR measures how much power sits at that peak and its harmonic compared to the rest of the band.
- **Artifact handling.** Camera auto-exposure jumps and head movement corrupt a few seconds at a time. These frames are detected and excluded, and heart rate is estimated as the median over clean 10-second windows.

## Results

FaceForensics++ (c23), 100 real videos, 100 Deepfakes and 100 NeuralTextures fakes built from them. Every video is cropped to its first 10 seconds so clip length can't act as a cue.

**1. "Fakes have a weaker pulse" doesn't hold.** Overall pulse strength (SNR), the cue earlier physiological detectors relied on, separates real from fake no better than chance (AUC 0.45–0.47). This is consistent with Seibold et al. (2025).

**2. NeuralTextures leaves a regional fingerprint.** NeuralTextures only re-renders the mouth area. Comparing each fake with the real video it was made from:
- The pulse amplitude in the **cheeks drops by a median of 17%** (lower in 80 of 100 pairs, p ≈ 10⁻¹⁰).
- The **forehead, outside the edited area, is unchanged** (p = 0.42).
- The forehead-to-cheek amplitude ratio rises in 82% of pairs.

The effect holds with POS and CHROM and at 6 s, 10 s and full length. It disappears with the plain green channel, which mixes in brightness changes from motion and lighting.

**3. Deepfakes add flicker, not a missing pulse.** Deepfakes show *more* pulse-band variation than their source videos, and much more high-frequency color flicker in the cheeks (median +55%, higher in 77% of pairs, p ≈ 10⁻⁹). Both fit frame-by-frame face synthesis.

![Paired comparison of each fake with its own source video](figures/paired_c23.png)

**4. As a stand-alone detector, it's modest.** These are cross-validated AUCs from logistic regression. Folds are disjoint by source video, so a real video and every fake made from it are always on the same side, and the split is repeated 20 times. People differ a lot in baseline pulse strength, so an effect that's clear when a fake is compared with its own source is much weaker without that reference.

| | global SNR | pulse features | pulse + flicker | shuffled labels |
|---|---|---|---|---|
| real vs Deepfakes | 0.45 | 0.54 | **0.68** | 0.51 |
| real vs NeuralTextures | 0.46 | **0.60** | **0.61** | 0.50 |
| real vs both | 0.47 | 0.55 | **0.61** | 0.49 |

![ROC curves](figures/roc_c23.png)

**Limitations.**
- The sample is 100 videos per class, at one compression level (c23).
- These are YouTube talking-head videos with a lot of head motion.
- The face regions come from a box detector, not landmarks.
- The NeuralTextures effect could be lost pulse or the renderer smoothing skin color over time. Both are consequences of the manipulation, but this analysis can't separate them.

## Project structure

```
rppg/
  methods.py         GREEN, CHROM and POS
  dsp.py             filtering, heart-rate/SNR estimation, artifact detection, windowed estimates
  video.py           face tracking and per-region color extraction (files or live webcam)
  features.py        per-video pulse and flicker features for real-vs-fake analysis
extract_pulse.py     heart rate, plots and signal CSV for one video
extract_features.py  features for a whole FaceForensics++ download (parallel, cached)
evaluate.py          paired tests, cross-validated classifiers and figures
tests/               unit tests on synthetic signals with known answers
figures/             result figures
models/              OpenCV Haar face detector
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

Reproduce the results (after downloading FaceForensics++, see below):

```bash
python extract_features.py data                                # about 15 min; caches color traces in cache/
python evaluate.py results/features_c23.csv --cache cache/c23  # tables, tests and figures in results/
```

Each run prints per-region estimates and saves `results/<name>_pulse.png` (pulse signals, spectra, heart rate over time) and `results/<name>_signals.csv`.

## Status

- [x] Pulse extraction with GREEN, CHROM and POS
- [x] Jitter-suppressing face tracker and motion/lighting artifact detection
- [x] Unit tests on synthetic signals
- [x] Per-video pulse features on FaceForensics++ (real vs. Deepfakes vs. NeuralTextures)
- [x] Paired analysis and classifiers with source-video-disjoint splits
- [ ] Validate against a reference heart rate (smartwatch)
- [ ] Robustness to compression (c23 vs. c40)
- [ ] Web demo

## Data

[FaceForensics++](https://github.com/ondyari/FaceForensics) (Rössler et al., ICCV 2019), used under its non-commercial research terms. Videos are not redistributed here. After your access request is approved, `bash download_subset.sh` downloads 100 real, 100 Deepfakes and 100 NeuralTextures videos (c23).

## References

- Wang, den Brinker, Stuijk & de Haan. *Algorithmic principles of remote PPG.* IEEE TBME, 2017. (POS)
- de Haan & Jeanne. *Robust pulse rate from chrominance-based rPPG.* IEEE TBME, 2013. (CHROM)
- Verkruysse, Svaasand & Nelson. *Remote plethysmographic imaging using ambient light.* Optics Express, 2008. (GREEN)
- Rössler et al. *FaceForensics++: Learning to detect manipulated facial images.* ICCV, 2019.
- Seibold et al. *High-quality deepfakes have a heart!* Frontiers in Imaging, 2025.
- Netherlands Forensic Institute. *Do deepfakes have a heartbeat?* Forensic Science International: Reports, 2026.

```bibtex
@inproceedings{roessler2019faceforensicspp,
  author    = {Andreas R\"ossler and Davide Cozzolino and Luisa Verdoliva and Christian Riess and Justus Thies and Matthias Nie{\ss}ner},
  title     = {Face{F}orensics++: Learning to Detect Manipulated Facial Images},
  booktitle = {International Conference on Computer Vision (ICCV)},
  year      = {2019}
}
```
