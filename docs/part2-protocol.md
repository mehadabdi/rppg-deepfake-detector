# Part 2 protocol: fully generated video

Fixed on 17 December 2026, before any SynthForensics video was downloaded. Only the dataset card and file layout have been read. Any later change is recorded under [Deviations](#deviations), with the date and the reason, before the analysis it affects is run. Part 1 results are at commit `353b003`.

## What Part 2 asks

Part 1 found two effects in FaceForensics++ fakes, each measured against the same face's forehead: a weaker cheek pulse after NeuralTextures, and extra cheek color noise after Deepfakes. Both methods edit a real video, so the rest of the face keeps the real person's pulse. Text-to-video (T2V) and image-to-video (I2V) models generate every frame. There's no source video to inherit a pulse from and no untouched region to compare against.

Earlier work points both ways. The NFI (2026) found rPPG informative for fully generated videos. Harraq & Aldwairi (2026) found that on talking-face and reenactment fakes, rPPG-style detectors score almost perfectly from the background and the full frame as well as from the face, and better from the 4–12 Hz band than from the pulse band. A single accuracy number can't tell a pulse apart from these other signals, so Part 2 asks separate questions:

1. **Pulse detectability.** Is there a pulse-like signal on generated faces?
2. **Physiological consistency.** When there is one, does it behave like blood flow?
3. **Temporal artifacts.** Is there extra color flicker above the pulse band?
4. **Generalization.** Does a detector built from these measurements work on generators it never saw, and does it beat baselines that don't look for a pulse at all?
5. **Decoder rhythm** (added 18 December 2026). Does the video carry the fixed beat of a generator's decoder?

## Data

**Generated.** [SynthForensics](https://huggingface.co/datasets/SynthForensics/SynthForensics) (CC BY-NC 4.0), eight open generators. CogVideoX, Wan2.1, SkyReels-V2, MAGI-1, Helios, LTX-2.3 and daVinci-MagiHuman have T2V and I2V versions, and Self-Forcing is T2V only, for 15 generator–mode combinations. Each clip is made from one FF++ or DFD source video: T2V clips from a caption of it, I2V clips from one of its frames. The CRF 23 versions are used, the closest match to FF++ c23.

**Real.** The FF++ original (c23) of each source video. DFD originals (c23) for the cross-dataset control, downloaded with the FF++ script.

**Splits.** SynthForensics' `train.json`, `val.json` and `test.json`, which follow the official FF++ split by source video. Everything made from one source video stays in that video's split. DFD-derived clips are test only.

**Held-out generators.** LTX-2.3 and daVinci-MagiHuman are never used for training, tuning, thresholds or calibration. Both came out in 2026, and daVinci-MagiHuman is built for realistic people, so they're the closest in the set to what people will upload to the website. The other six are the development generators (11 combinations).

**Sample.** Drawn with seed 20261217 once the split files are downloaded, and committed as ID lists before any video is analyzed. In train, val and DFD, a source video is only assigned combinations its real video can be matched to by frame rate (see Preprocessing), with counts kept as even as possible. The test set takes every combination.

| set | source videos | generated clips |
|---|---|---|
| train | all 720 FF++ train IDs | up to 4 development combinations each (2,880) |
| val | all 140 FF++ val IDs | up to 5 development combinations each (700) |
| test | all 140 FF++ test IDs | all 15 combinations each (2,100) |
| DFD test | 120 DFD IDs | up to 5 of the 15 combinations each (600) |

If disk space forces a smaller train or val set, it's cut before any video is analyzed, by keeping the first IDs of the seeded list. The test sets are never cut. Missing or unreadable files are counted and reported, not replaced.

## Preprocessing

The same for every clip, real or generated.

- **Length.** The first 4.0 s, the shortest clip length in SynthForensics. Shorter clips are excluded and counted.
- **Frame rate.** Nothing is ever interpolated. Each generated clip is compared with real clips at nearly the same frame rate: a real clip is decimated (every *k*-th frame kept) to the rate closest to the generator's, and used only if the two rates differ by less than 10%. Of the 300 FF++ originals already downloaded, 53% are 25 fps and 45% are 30 fps, so 24–25 fps generators pair with 25 fps reals, 16 fps generators with 30 fps reals decimated to 15 fps, and 8 fps generators with either (25 ÷ 3 or 30 ÷ 4). Unmatched pairs are counted and reported. This matters because per-frame noise spreads over a frequency range that grows with the frame rate. With the same per-frame noise, an 8 fps clip has about 3× the noise power per Hz of a 25 fps clip, which lowers pulse SNR by about 5 dB and raises flicker power, with nothing to do with how the clip was made. Frames are dropped without filtering first, so real and generated clips keep the same per-frame noise (see More checks for a filtered version). The write-up includes a table of each generator's frame rate, the real clips it was matched with and the bands that frame rate allows.
- **What the matching drops.** For each combination, the write-up reports how many pairs were kept and dropped, which source frame rates were dropped, and whether kept and dropped source videos differ in resolution, face size, brightness and bitrate. 25 fps is the TV standard in Europe and most of the world, and 30 fps in the Americas and Japan, so different generators may end up tested on different kinds of source video. Each generator's results are also reported on all of its clips, compared unpaired with every real clip matched to its frame rate, next to the paired results.
- **Regions.** The Part 1 landmark regions (YuNet on every frame, seven skin regions) and a pooled face, the pixel-weighted mean of the seven. Two background patches: squares with sides 10% of the frame height in the top-left and top-right corners, inset 5%. A patch that overlaps the face box (enlarged 20%) in more than 10% of frames is dropped for that clip. The full frame is a third control region.
- **Signals.** POS on each region's mean RGB, as in Part 1. Spectra use the whole 4 s window (Hann, zero-padded), so frequency resolution is about 0.25 Hz, or 15 BPM.
- **Bands, kept separate.** Pulse: 0.7–3.0 Hz (42–180 BPM), within 80% of Nyquist down to 7.5 fps. Flicker: 4 Hz up to 0.4 × the frame rate (the lower of the two in a pair), capped at 12 Hz. Where that band is under 2 Hz wide (below 15 fps), flicker isn't measured.
- **Dropped from Part 1's features.** The flicker ÷ pulse-band power ratio, and frame-to-frame jitter (plain and windowed). Both mix the two bands.
- **Face size.** The pixel count of the seven regions is recorded for every clip.

## Q1. Pulse detectability

- **Pulse SNR** of the pooled face, as in Part 1: power within 0.1 Hz of the highest peak and 0.2 Hz of its first harmonic, relative to the rest of the band, in dB.
- **Peak ratio:** the highest peak's power over the next-highest peak at least 0.5 Hz away (log). A low value means there are two candidate heart rates.
- **Detectable pulse:** SNR at or above the 10th percentile of real train clips at the same frame rate, so about 90% of real clips pass by design. Thresholds come from real train clips only and are frozen before any val or test clip is scored.
- **Reported:** pass rates for real clips and for each combination, and paired comparisons of both measures.
- **Exploratory: periodic generation artifacts.** Video generators decode frames in fixed groups (often 4 or 8 frames per latent frame), and some generate in longer chunks. The boundaries can leave a periodic artifact at the frame rate divided by the group length, and that can fall inside the pulse band: an 8 fps clip decoded in groups of 4 can carry a 2 Hz artifact, which reads as 120 BPM. Pulse-band peaks in generated clips are checked against these frequencies.

## Q2. Physiological consistency

Real blood flow reaches the whole face at almost the same moment, and it changes red, green and blue in a typical ratio. These measures are computed on clips that pass Q1 (paired tests use pairs where both clips pass) and, as a secondary analysis, on all clips. The face heart rate is the highest pulse-band peak of the pooled face.

- **Rate agreement:** the difference in BPM between the forehead's and the cheeks' heart rates.
- **Coherence** between the forehead and cheek pulse signals at the face heart rate (2 s segments, 50% overlap). The phase difference there, which should be near zero for real skin, is reported alongside.
- **Cheek ÷ forehead pulse amplitude** (log), the Part 1 NeuralTextures measure.
- **Harmonic ratio:** power at twice the heart rate over power at the heart rate, where twice the heart rate is below 0.4 × the frame rate.
- **RGB signature.** At the face heart rate, the pulse amplitudes of the normalized channels give log(R/G) and log(B/G). Their mean and covariance come from real train clips that pass Q1 and are frozen before any val or test clip is scored. The measure is each clip's Mahalanobis distance from that mean. No calibration uses val or test data.
- **Exploratory: rhythm.** 4 s holds about 4 to 8 beats at typical heart rates, too few for claims about beat-to-beat variability.

## Q3. Temporal artifacts

Measured only where the flicker band is at least 2 Hz wide.

- **Flicker power** of the pooled face (log), green channel as in Part 1, with red and blue reported alongside.
- **Cheek ÷ forehead flicker power** (log), the Part 1 Deepfakes measure.
- **Face ÷ background flicker power** (log).
- **Exploratory:** flicker peaks at the group and chunk frequencies from Q1.

## Q4. Generalization

**Detectors.** The two rPPG detectors and the format-only baseline use Part 1's model unchanged: logistic regression (C = 0.05) and a random forest (300 trees, at least 3 samples per leaf) with balanced class weights, probabilities averaged. Nothing is tuned.

- **Face** (main detector): the Q1–Q3 measures from the face regions, including the within-face ratios.
- **Background:** the same measures from the background patches and the full frame.
- **Format only:** frame width and height, face size, face brightness and head motion.
- **CLIP reference:** frozen CLIP ViT-B/32 embeddings of the face crop in 8 evenly spaced frames, averaged, with logistic regression (C = 1). Harraq & Aldwairi found frozen CLIP features did as well as rPPG features.

A measure that can't be computed at a clip's frame rate is filled with the training median. Real and generated clips are matched by frame rate, so this can't separate them.

**Training.** The train split of the six development generators, T2V and I2V, each generated clip with its frame-rate-matched source real.

**Development.** Leave one generator out: train on five, score the sixth on val. Run as often as needed.

**Final test, run once.** Train on all six development generators, then score:

1. the test split of the six development generators,
2. the test split of the two held-out generators,
3. DFD-derived clips against DFD reals,
4. DFD reals alone, as the share wrongly flagged as generated.

AUC is computed per combination (generated clips against real clips matched to their frame rate) and averaged over combinations. Balanced accuracy at a 0.5 threshold is the secondary number.

**Reading the result.** A held-out AUC close to the leave-one-out AUC means the cues carry over to new generators. A large drop means the detector learned traits of particular generators. If the CLIP or format-only baseline matches the face detector on the held-out generators, or the background detector matches it anywhere, the write-up says so plainly.

## Q5. Decoder rhythm

*Added on 18 December 2026, after the first development results and before any test clip was processed (see Deviations).*

Most open video generators decode video in groups of frames. A causal video VAE decodes the first frame on its own and then a fixed number of frames per latent step, and decoding quality differs with position in the group. The frame counts in the metadata fit this: 81 = 1 + 4 × 20 (Wan2.1, Self-Forcing), 97 = 1 + 4 × 24 (SkyReels-V2) and 49 = 1 + 4 × 12 (CogVideoX). LTX-2.3 decodes in groups of 8, and MAGI-1 also generates in 24-frame chunks. That leaves a fixed beat in sharpness and motion that camera footage doesn't have (VAE Rhythm, 2026; The Rhythm of Generated Video, 2026). The idea comes from those papers. What's new here is testing it on face video under this protocol's frame-rate matching, format baseline and held-out generators.

**Measures.** For each frame of the first 4.0 s, using the whole frame in gray, resized to 320 px wide with area interpolation:

- *sharpness*: the variance of the 3×3 Laplacian
- *change*: the mean absolute difference from the previous frame

A *rhythm score* at period P splits the series into whole cycles of P frames from the first frame, averages each position across the cycles, and divides the gap between the highest and lowest position average by the series mean. The four primary measures are sharpness and change at P = 4 and P = 8. Exploratory: P = 24 (MAGI-1's one-second chunks; only four cycles fit in 4 s).

**Comparisons.** As for Q1–Q3: each generated clip against its own source real at the matched frame rate, paired tests with Benjamini–Hochberg within Q5, and separation on val with the direction taken from train.

**Controls.** Frame shuffle, real vs real, shuffled labels, filtered decimation and the CRF 40 rerun apply as they do to Q1–Q3. One more is specific to Q5:

- **Identical re-encoding.** Codecs add periodic structure of their own, such as H.264's pattern of frame types. Both clips of every pair are decoded and re-encoded with the same command (ffmpeg, libx264, CRF 23, preset medium, yuv420p, other settings at their defaults), and Q5 is repeated. If the separation disappears, it came from the encoding, not from the generator.
- **Frame types.** H.264 can make a beat of its own. With x264's default settings, low-motion video is mostly coded as P B B B, with B-frames at a coarser quantizer, and in development files this pattern often lines up with the decoder's groups. Re-encoding can't remove it, because an earlier encode stays in the pixels. So each frame's picture type (I, P or B) is recorded, and each B-frame is classed by its place in its run of B-frames. Within each clip, log sharpness is regressed on the frame's class, and log change on the classes of the frame and the one before it. The residuals are folded at P = 4 and 8 like the main measures, and the score is the gap between the highest and lowest position average. These four frame-type-adjusted measures are compared like the main ones. A clip whose frame types repeat exactly with the period carries no information here and is left out, so this control can confirm a decoder beat but can't rule one out.

**Detectors.** Two more, trained and scored exactly as in Q4: *rhythm* (the four Q5 measures) and *face + rhythm* (the face detector's measures plus the four Q5 measures). LTX-2.3, which is held out, decodes in groups of 8, while the development generators with known decoders use groups of 4. So the held-out score shows whether a detector learned the idea of a beat or just one particular beat.

**Reading the result.** The beat counts as a trace of the generator only if it separates generated from real clips at the matched frame rate, disappears when frames are shuffled, survives identical re-encoding and still separates once frame types are accounted for. If it fails the re-encoding test, the write-up calls it an encoding difference between the datasets. If it fails only the frame-type test, the write-up says it can't be told apart from H.264's own pattern.

## Controls

Every Q1–Q3 measure is also computed on the control inputs below, through exactly the same extraction and scoring. For each measure, *separation* is its single-feature AUC between generated and real clips, with the direction taken from train data and frozen.

1. **Background patches.** A pulse-like peak in the background is never read as a pulse. The background tests whether a difference between real and generated clips is video-wide (codec, lighting, the generator's whole output) rather than on the face. A face result counts as face-specific only if face separation minus background separation has a 95% interval above zero.
2. **Full frame.** The same test at the coarsest scale.
3. **Frame shuffle.** Frames are put in random order (fixed seed) before extraction. This removes all timing and keeps each frame's content. A difference that survives shuffling comes from single frames, not from anything over time, and is reported that way.
4. **Real vs real (cross-dataset).** FF++ originals against DFD originals, matched by frame rate the same way. This is a cross-dataset control, not a camera control: the two sets also differ in compression, recording conditions, subjects and resolution. If FF++ and DFD reals separate on a measure at least as well as real and generated clips do, the measure is reported as mostly tracking where a video came from.
5. **Shuffled labels.** Each detector is retrained 10 times on shuffled labels. The mean AUC must fall within 0.45–0.55. If it doesn't, something leaks, and analysis stops until it's found.

More checks:

- **Filtered decimation.** Dropping frames without filtering lets fast changes, such as mouth movement while talking (about 4–5 Hz), fold into the pulse band at 8 fps. Every frame-rate-matched comparison is repeated with each group of *k* real frames averaged into one before the pipeline runs, as if the camera's shutter stayed open for the whole frame. Averaging also lowers the real clips' noise, which is why it isn't the main method. If a conclusion changes, both versions are reported.
- **Face size.** Bigger faces average away more noise. Every paired comparison is repeated with each measure adjusted for log face size, using a linear fit per measure made on real train clips only and frozen. If a conclusion changes, both versions are reported.
- **Compression.** The final test is rerun on the CRF 40 versions and the FF++ c40 originals, with everything frozen. FF++ originals were compressed by YouTube and again for FF++, while generated clips were compressed once. This check and the cross-dataset control limit that difference but can't remove it.

## Statistics

- The unit is the source video (for DFD, the actor). Intervals are 95% bootstrap intervals over source videos, 2,000 resamples.
- Paired tests compare each generated clip with its own source real at the matched frame rate: Wilcoxon signed-rank, two-sided, on log values for powers and ratios. Effect sizes are the median paired change and the share of pairs where the generated clip is higher.
- Benjamini–Hochberg at 5% within each question, across its measures and combinations: Q1 has 2 measures, Q2 has 5, Q3 has 3 and Q5 has 4, each over up to 15 combinations.
- Everything is reported, including null and negative results.

## Order of work

1. Commit this protocol.
2. Download the split files and metadata (no video), build the seeded ID lists and commit them.
3. Download the videos and process train and val only.
4. Develop on train and val: set the thresholds, calibrations and adjustments, and run leave-one-generator-out and the controls. Code can change freely here. Changes to anything fixed in this file go under Deviations.
5. Freeze, once the WHOOP check passes: commit the code, thresholds, calibrations and trained models, and tag the commit `part2-frozen`.
6. Only then process the test split, the DFD clips, the CRF 40 versions and the external set, and score them once.
7. Write up.

## Sanity check: WHOOP

A 60 s webcam recording of a still face, lit from the front, while a WHOOP strap records heart rate. The pipeline's heart rate for the full minute should be within 5 BPM of WHOOP's average over the same minute. The two top background corners go through the same steps, and if the wall's heart rate is within 5 BPM of the face's, the light is beating too (a flickering lamp, a changing screen), so the recording is redone instead of counted. If it misses, the cause is found before the freeze: a bug gets fixed, a bad recording gets redone, and no setting is tuned to make this one recording match. Downloading and development don't wait for this check. The error of single 4 s windows is reported too, since that's the clip length in Part 2. This checks that the pipeline finds a real pulse on a real camera. It says nothing about generated video, and WHOOP is a reference, not ground truth.

## External check

Clips from commercial generators (Sora, Veo and others) that clearly show a face, plus a few real phone videos recorded for this with the consent of everyone in them. Scored once after the freeze, with the frozen detector and the Q1–Q3 measures, and reported as the share of generated clips flagged and the share of real clips flagged. If the NFI's (2026) commercial text-to-video set can be obtained, it's added under the same rule. None of these clips touch training or tuning. The set is small and uncontrolled, so it's a demonstration, not a benchmark.

## Known limitations

- 4 s clips give about 15 BPM resolution, so heart-rate agreement is coarse and rhythm is exploratory.
- Frame-rate matching keeps about half the pairs for the 16 and 24–25 fps generators, and the kept pairs may not represent the rest (see What the matching drops).
- A T2V clip shares a caption with its source video, not a person, so pairing controls less for T2V than for I2V.
- Real and generated clips have different compression histories (see Compression).
- Open generators only. Commercial models appear only in the small external check.
- The decoder rhythm can be erased by the re-encoding that social platforms apply, and the decoders of commercial models are unknown. Beyond the CRF 40 check and the external set, Q5 says nothing about such videos.

## Data use

FF++, DFD and SynthForensics are used for non-commercial research only, under their terms. No video or frame from them is committed, posted or shown on the website. Figures show aggregate statistics only.

## Deviations

- **17 December 2026, before any data was downloaded.** Changed after an outside review: a table of each generator's frame rate and usable bands; a filtered version of every frame-rate-matched comparison, with frames averaged before they're dropped; a softer WHOOP rule (find the cause of a miss, never tune to one recording, required before the freeze rather than before development); and reporting of the pairs dropped by frame-rate matching, with results on all clips next to the paired results.
- **18 December 2026, after the first development results, before any test clip was processed.** Added Q5 (decoder rhythm) with its measures, controls and two detectors. Reason: on development data, the pulse measures don't find a heartbeat in these 4-second clips, real or generated. On real faces the pulse is no stronger than in the background corners, and forehead and cheeks agree on the heart rate no more often than two background corners do. The idea comes from two November 2026 papers and from looking at development data: a 4-frame rhythm in frame brightness in the existing traces, and in sharpness and frame-to-frame change on 44 train and val clips. So Q5's development results are not independent of this decision. The test split is still unprocessed, so its results will be.
- **18 December 2026, after a trial run of the Q5 code on 44 train and val pairs, before any Q5 development results.** Added the frame-type control to Q5 and to its reading rule. Reason: while writing the extraction, the encoder settings stored in the files showed that SynthForensics' CRF 23 clips and the FF++ c23 originals were both made by x264 with its default B-frame settings, and their frame types are mostly P B B B. That can make a 4-frame beat in step with the decoder's groups, and identical re-encoding can't remove a pattern already in the pixels. The trial's results were seen before this change.
- **18 December 2026, after an earlier recording missed (63 BPM against WHOOP's 76).** Added the wall rule to the WHOOP check. It was set before the next recording was made and written into whoop_check.py before that recording was analyzed. Reason: a light that flickers or a screen that changes can put a beat on the face that isn't a pulse, and the wall picks up the same beat without having a pulse of its own.
- **18 December 2026, before the freeze.** The WHOOP check took three recordings. The first doesn't count: the wall and the face both peaked at 63.3 BPM, against WHOOP's 76, so the beat wasn't a pulse, and the wall rule, added because of this recording, voids it. It's listed so the reason for that rule is on record. The second missed with a clean wall, at 80.4 BPM against 73. No bug was found: a pulse planted in that recording's face trace was recovered every time down to 0.05% of the green level. The heartbeat was in the raw color, but as a brightness change about equal in red, green and blue, which POS removes by design, so nothing in the pipeline was changed. The third was recorded closer to the camera and declared the last one before it was made. It passed with a clean wall, at 73.8 BPM against 75. The pass is narrow: a peak at 51.9 BPM was 99% as tall, and only 1 of 15 four-second windows came within 5 BPM. On this webcam the pipeline finds a pulse over a full minute, only just, and not in 4 s clips, which matches the development results.
- **20 December 2026, before the external check was scored.** The real side of the external check is 31 clips from Pexels, not phone videos recorded with consent: none were recorded. A clip was used if it shows one person, with the face in view and inside the frame from the first second for at least five seconds, no cut in that time, nothing covering the forehead or cheeks and no one else in the shot, at 1080p or smaller (the generated clips run from 360p to 1080p), and only one clip per shoot, the one with the lowest Pexels number. Some Pexels uploads are AI-generated, so a clip also had to be uploaded before 2022, before generators could make realistic people, or come from an uploader whose account was checked by hand and is a videographer's portfolio of real shoots: 23 clips meet the first and 8 the second. These rules were settled while choosing the clips, from what the clips show, before any of them was scored. Of 40 clips downloaded, 9 were left out. [docs/external-real-clips.csv](external-real-clips.csv) lists all 40 with their Pexels numbers, the upload date where the file carries one, their SHA-256 and the reason each was used or left out. score_external.py is unchanged, so its docstring still describes phone videos.

## References

- SynthForensics. NeurIPS, 2026. [huggingface.co/datasets/SynthForensics/SynthForensics](https://huggingface.co/datasets/SynthForensics/SynthForensics)
- Harraq & Aldwairi. *Pulse or Provenance? What rPPG-Based Deepfake Detectors Learn.* arXiv:2611.13992, 2026.
- Netherlands Forensic Institute. *Do deepfakes have a heartbeat?* Forensic Science International: Reports, 2026.
- de Haan & Jeanne. *Robust pulse rate from chrominance-based rPPG.* IEEE TBME, 2013. (SNR definition)
- de Haan & van Leest. *Improved motion robustness of remote-PPG by using the blood volume pulse signature.* Physiological Measurement, 2014. (RGB signature)
- Radford et al. *Learning transferable visual models from natural language supervision.* ICML, 2021. (CLIP)
- *VAE Rhythm: Temporal Decoding Traces for AI-Generated Video Detection.* arXiv:2611.21114, 2026.
- *The Rhythm of Generated Video: Latent Chunking Leaves Periodic Traces in Compressed Bitstreams.* arXiv:2611.22996, 2026.
- Dufour & Gully. *Contributing data to deepfake detection research.* Google AI Blog, 2019. (DFD)
