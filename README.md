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

## Project structure

```
rppg/
  methods.py      GREEN, CHROM and POS
  dsp.py          filtering, heart-rate/SNR estimation, artifact detection, windowed estimates
  video.py        face tracking and per-region color extraction (files or live webcam)
extract_pulse.py  command-line tool: heart rate, plots and signal CSV for one video
tests/            unit tests on synthetic signals with known heart rates
models/           OpenCV Haar face detector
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

## Status

- [x] Pulse extraction with GREEN, CHROM and POS
- [x] Jitter-suppressing face tracker and motion/lighting artifact detection
- [x] Unit tests on synthetic signals
- [ ] Validate against a reference heart rate (smartwatch)
- [ ] Per-video pulse features on FaceForensics++ (real vs. Deepfakes vs. NeuralTextures)
- [ ] Classifier with source-video-disjoint train/test splits
- [ ] Robustness to compression (c23 vs. c40)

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
