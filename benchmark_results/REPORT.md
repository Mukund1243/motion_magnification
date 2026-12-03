# Motion magnification app: ground-truth benchmark and aliasing-formula study

Date: 2026-12-02. Dataset: `/Volumes/Expansion/motion magnification/` (`index.csv`, built in the earlier dataset-download work).
Code tested: `magnify.process_video` (magnification) → `magnify.analyze_vibration` (the app's frequency), **unchanged**.
Harness: `dataset_tools/run_benchmark.py`, `formula_study.py`, `summarize.py`. Code issues: [CODE_REVIEW.md](CODE_REVIEW.md).

## 1. Summary

- **The frequency the app shows is almost never right.**
  - It matches the ground truth on **2–3 % of 145 videos**. A random peak would match about 9 % of the time.
  - On synthetic clips it lands at **2× the true frequency**, folded at Nyquist. The app takes the FFT of the flow *magnitude*.
  - On real clips, **58 %** of its peaks fall in the lowest 3 FFT bins (drift or the startup transient), and **31 %** sit on a lamp-flicker alias (rods 88 %).
- **The same flow measured with direction (signed flow, a few-line change) matches on 39 %.**
  - On the original, unmagnified video it matches on **57 %**.
  - On the *raw, unmagnified* synthetic videos (easy, medium and hard, lossless) it matches on **100 %**. When it matches, the median error is **0.03 Hz (0.33 %)**.
- **Magnification makes frequency estimation worse, not better.**
  - On hard synthetic clips (0.01–0.05 px motion) signed flow goes from 100 % on the raw video to **12 %** after `process_video`.
  - Magnifying noise plus H.264 crf-23 re-encoding plus the startup transient bury the sub-pixel motion.
  - Alpha 20 instead of the default 100 recovers part of this (section 5).
- **Your aliasing formula, `F = round(f_true/fps)·fps + f_alias`, is right only when the true frequency is just *above* a multiple of fps.**
  - With perfect alias detection it gives the right answer for **46 %** of the 242 above-Nyquist tones.
  - **58 %** of tones (141/242) lie just *below* k·fps, where the alias must be subtracted.
  - The fix `F = k·fps ± f_alias` (sign = which side of k·fps) is right for **100 %**.
  - The bigger limit is detection. The app's peak finds the alias for **0 %** of tones, signed flow for 13 %.
- **Real-data surprise: lamp flicker.**
  - The vibrometry-rod and Visual Mic videos contain strong **120 Hz and 240 Hz** brightness flicker (2× and 4× 60 Hz mains).
  - Flow reads it as motion. It shows at 120/240 Hz at 2500 fps, folds to **5 Hz and 10 Hz** at 125/62.5/31.25 fps, and folds to **100 Hz** at 220 fps.
  - It is the dominant peak in most rod clips. Some "matches" (copper mode 1 = 5.13 Hz vs flicker alias 5.0 Hz) are coincidences.
  - It is brightness, not motion: a static background strip with no rod or plant has a 120 Hz line 3.6 × 10⁶ (rod) and 2.3 × 10⁷ (Plant) times the median spectrum level.

## 2. What was tested

| Set | Shutter | Below Nyquist | Above Nyquist | GT type |
|---|---|---|---|---|
| synthetic (easy / medium / hard + hard H.264 copies) | global | 16 | 16 | exact |
| synthetic | rolling | 16 | 16 | exact |
| real: printer_bed, vibrometry_rods, visualmic MIDI, Lado-Roigé shaker | global | 13 | 22 | measured / derived / known excitation |
| real: printer_bed, rods (rolling re-samples), visualmic MIDI, KitKat, CAMELOT, tree_sway | rolling | 29 | 17 | measured / derived |
| **total** | | **74** | **71** | **145 videos, 0 failures** |

**Skipped:** speech-only clips (Mary_Had, chips1_speech, Raven), which have no numeric GT; `.mraw` raw files (their AVI copies were used); `demo_no_gt/`; and `dmd_structures`.

**Pipeline per video:**
1. **Prepare:** large or unreadable inputs (.cine, .MOV, >512 px) are copied losslessly (FFV1) and downscaled to 512 px (rods: 1024 px).
2. **Trim:** only the two 2200 fps Visual Mic MIDI recordings are trimmed. With your OK they use a 4 s window at the loudest part of the played audio (17 s took about 80 min per clip).
3. **Magnify:** the app's `process_video` with app defaults (alpha 100, λc 20).
   - Wide band: effective fl = 2 bins and effective fh = 0.49·fps.
   - We passed **2×** these values because the app's filter halves them (CODE_REVIEW #1).
   - `true_fps` from `index.csv` is used, not the header fps.
4. **Measure, on both the magnified and the raw video, with the same ROI:**
   - **app:** `analyze_vibration`, exactly what the graph shows.
   - **app_halved:** the app peak ÷ 2 (README workaround).
   - **signed:** FFT of the mean *signed* flow on the axis with more motion (same Farneback parameters as the app). We keep its top 3 peaks.
5. **ROI:**
   - Synthetic clips: from each clip's JSON, scaled to the processed size.
   - Real clips: one box per source, picked on a frame. CAMELOT uses the frame structure (not the person); the Lado clips exclude the text overlay.
6. **Score:** expected peak = `|f − fps·round(f/fps)|` for each GT tone.
   - Match if within **max(3 %, 2 FFT bins)**.
   - Tones within 3 bins of 0 Hz are not scored.
   - **chance** = the share of 0…Nyquist covered by the tolerance windows, i.e. how often a random peak would "match". It is high on clips with many tones (CAMELOT, MIDI).

**Harness check:** the raw-video app and signed peaks reproduce `index.csv`'s `detected_app_hz` and `detected_signed_hz` on all lossless synthetic clips. All 9 signed and 3 app differences are on the `_h264` copies.

## 3. Results (match rate, % of videos)

### 3.1 Overall and by set × shutter × regime

| | clips | app (what the app shows) | app ÷ 2 | signed (magnified) | signed (raw video) | signed top-3 (magnified) | chance |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **all** | 145 | **2** | 17 | **39** | **57** | 54 | 9 |
| real / global / above | 22 | 4 | 18 | 36 | 31 | 59 | 15 |
| real / global / below | 13 | 7 | 23 | 46 | 46 | 69 | 5 |
| real / rolling / above | 17 | 0 | 23 | 23 | 29 | 47 | 16 |
| real / rolling / below | 29 | 0 | 0 | 24 | 27 | 41 | 9 |
| synthetic / global / above | 16 | 0 | 25 | 50 | 93 | 50 | 4 |
| synthetic / global / below | 16 | 6 | 25 | 50 | 93 | 68 | 5 |
| synthetic / rolling / above | 16 | 0 | 12 | 50 | 81 | 56 | 4 |
| synthetic / rolling / below | 16 | 6 | 25 | 50 | 87 | 56 | 5 |

**Global vs rolling shutter:**
- With signed flow on the raw video, synthetic **global** clips score 93 % and **rolling** 81–87 %.
- The rolling misses are all hard or H.264 clips. Rolling shutter delays each row (30 µs per row on the synthetic clips, about 7 ms over the frame), but the delay is the same every frame, so a frame-level frequency does not move.
- On real data, rolling sources do worse (23–29 % vs 31–46 %), but that comes from the *sources* (CAMELOT, trees, flicker), not the shutter.

**Below vs above Nyquist:**
- With signed flow there is no systematic gap: the aliased peak is detected as well as a direct one.
- The difficulty above Nyquist is converting the alias back (section 4).

### 3.2 Synthetic, by difficulty (exact GT)

| tier | clips | app | app ÷ 2 | signed (magnified) | signed (raw) |
|:--|--:|--:|--:|--:|--:|
| easy (1–2 px) | 16 | 12 | 43 | 81 | **100** |
| medium (0.1–0.5 px, noise, two tones) | 16 | 0 | 43 | **100** | **100** |
| hard (0.01–0.05 px, low texture, drift), lossless | 16 | 0 | 0 | 12 | **100** |
| hard, H.264 copy | 16 | 0 | 0 | 6 | 56 |

- **"App ÷ 2" fails whenever 2f folds:** halving only works when 2f is below Nyquist.
- **Easy clips lose 19 % after magnification:** at alpha 100, a 1–2 px motion becomes 100+ px, the output clips (0…255) and adds harmonics. For example, 12 Hz at 30 fps reads as 6.02 Hz after magnification and 12.04 Hz raw.

### 3.3 Real sources

| source | shutter | clips | app | app ÷ 2 | signed (mag) | signed (raw) | signed top-3 | chance | what dominates |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| lado_roige_shaker | global | 3 | 0 | **100** | 67 | 67 | 100 | 1 | 19.97 / 49.98 Hz exact; 70 Hz clip dominated by the rig's 28.7 Hz (known) |
| printer_bed 1000 / 250 fps | global | 4 | 0 | 0 | 75 | 75 | 100 | 9 | 103.5–113 Hz = modes 104 / 116 ✔ |
| printer_bed 250 fps | rolling | 2 | 0 | 0 | 50 | 50 | 100 | 13 | same modes; one clip led by 6.5 Hz drift |
| printer_bed 125 / 50 fps | global | 4 | 0 | 0 | 0 | 0 | 0 | 18 | 0.003 px/frame motion; slow 6.5 Hz / 1.5 Hz drift wins |
| printer_bed 125 / 50 fps | rolling | 4 | 0 | 0 | 0 | 0 | 0 | 18 | same as global |
| vibrometry_rods | global | 16 | 12 | 25 | 38 | 19 | 62 | 10 | **lamp flicker**: 120/240 Hz at 2500 fps, 5.0/10.0 Hz aliases |
| vibrometry_rods | rolling | 8 | 0 | 50 | 50 | 25 | 75 | 13 | same; brass 4.75 Hz is the real mode 1 (4.78) |
| visualmic Chips2 | global | 4 | 0 | 0 | 75 | 100 | 75 | 15 | 195.9 Hz note: 196.02 (2200 fps) and 24.09 alias (110 / 55 fps) ✔ |
| visualmic Chips2 | rolling | 2 | 0 | 0 | 0 | 50 | 50 | 18 | magnified 220 fps led by the 100 Hz flicker alias |
| visualmic Plant | global | 4 | 0 | 0 | 0 | 25 | 50 | 15 | 120 Hz lamp flicker (and its 100 / 10 Hz aliases) |
| visualmic Plant | rolling | 2 | 0 | 0 | 0 | 50 | 0 | 18 | flicker |
| visualmic_kitkat 60 fps | rolling | 1 | 0 | 0 | 0 | 100 | 100 | 20 | raw 17.7 Hz ≈ a note alias; 20 % chance, weak evidence |
| camelot 25 fps | rolling | 18 | 0 | 0 | 17 | 22 | 28 | 13 | hammer-test transients + drift; see note |
| tree_sway | rolling | 9 | 0 | 0 | 33 | 33 | 56 | 1 | trout 0.23–0.25 ✔ (3/5); niwot 0.77 vs 0.71; manitou 7–9 Hz (tower / foliage) |

**Notes on the real data:**
- **CAMELOT:** GT is the *bare* frame (3.1 / 7.8 / 13.7 / 30.5 Hz).
  - Clips without added mass hit mode 1 at about 3.05 Hz in 4 of 7 (`WO`: 19, 20, 21 magnified; 1 only on the raw video). WO clips 22–24 are led by drift.
  - Clips with masses (`B10`, `B11` …) peak at **4.1–4.2 Hz** and 3.9 Hz. That fits mass-shifted modes, which the bare-frame GT does not cover, so these count as "misses" that may be correct.
- **App peak on real video:** 0.5 Hz on printer_bed and 0.014–0.06 Hz on CAMELOT and Visual Mic. That is the lowest FFT bin, i.e. the startup flash and drift (CODE_REVIEW #4, #5). The app never searches only inside its own [fl, fh] band.
- **Lamp flicker is not motion,** but brightness-based optical flow reads it as motion. A fix: band-stop the folds of 100 / 120 / 200 / 240 Hz, or remove the frame-mean brightness before computing flow.

## 4. Above-Nyquist: your formula and fixes

Your formula: `k = round(f_true / fps)`, `F_true = k·fps + f_alias`, where f_alias is the peak in the app's graph.
It is evaluated on **242 tones above Nyquist** (every GT tone of every above-Nyquist clip) for 4 inputs:
- **oracle:** the exact alias, i.e. perfect detection. This isolates the formula itself.
- **app:** the app's peak, which is what you would read off the graph.
- **app ÷ 2.**
- **signed:** the closest of the signed-flow top-3.

### 4.1 Results

| input | alias detected | **A: as written** (k·fps + f_alias) | **B: signed fold** (k·fps ± f_alias) | C ±10 % prior | C ±20 % | C ±50 % |
|:--|--:|--:|--:|--:|--:|--:|
| oracle (perfect) | 242/242 | **46 %** | **100 %** | 60 % | 32 % | 7 % |
| signed flow | 32/242 (13 %) | 34 % of those | **100 %** of those | 69 % | 34 % | 0 % |
| app ÷ 2 | 6/242 (2 %) | 0 % | 100 % | 100 % | 0 % | 0 % |
| app (graph peak) | 1/242 (0 %) | 0 % | 100 % | 100 % | 0 % | 0 % |

The C columns are computed on the tones whose alias was detected.

**Worked examples:**

| clip | fps | true f | alias | k | A (as written) | B (± fix) |
|:--|--:|--:|--:|--:|--:|--:|
| printer_bed mode 3 | 125 | 192 | 58 | 2 | **308** ✘ | 192 ✔ |
| printer_bed mode 1 | 125 | 104 | 21 | 1 | **146** ✘ | 104 ✔ |
| aluminum rod mode 5 | 62.5 | 408.9 | 28.6 | 7 | **466.1** ✘ | 408.9 ✔ |
| Chips2 note G3, *measured from video* | 110 | 195.9 | 24.09 | 2 | **244.09** ✘ | **195.91** ✔ |
| Plant note D4, *measured from video* | 55 | 293.8 | 18.24 | 5 | 293.24 ✔ | 293.24 ✔ |

### 4.2 Problems with the formula as written

1. **Sign error.** Folding is `f_alias = |f − k·fps|`, so `f = k·fps + f_alias` *or* `k·fps − f_alias`. The formula always adds.
   - It is right only when f is in the upper half of a fold.
   - Here that is 101 of 242 tones (42 %). With a 3 % tolerance, a few small aliases also pass, which gives the 46 %.
2. **k needs f_true.** `k = round(f_true/fps)` uses the answer you are trying to find. Without a prior estimate of f, k is unknown: any `m·fps ± f_alias` fits the same video equally well.
3. **The input is wrong.** f_alias is "the peak in the app's graph". That peak is usually 2·f (folded again), drift, or flicker, so even the right formula gets a wrong input. Only 1 of 242 tones had the app peak at the alias.
4. **Near-0 and near-Nyquist aliases are ill-posed.**
   - When f is close to k·fps, the alias is near 0 Hz and sits under drift (e.g. steel mode 3: 126.6 Hz at 125 fps → 1.6 Hz).
   - When f is close to (k+½)·fps, the + and − answers are nearly equal and cannot be told apart.
5. **Several tones fold together.** With 5–6 modes, aliases can coincide (rods at 31.25 fps: modes 4 and 5 both → 2.65 Hz), so one peak maps to several true frequencies.

### 4.3 Fixes tried

- **B. Signed fold (recommended minimum fix).** Right on **100 %** of correctly detected aliases. It still needs to know which side of k·fps the true frequency is on (a rough prior).

  ```
  k = round(f_prior / fps)
  F = k·fps + f_alias   if f_prior ≥ k·fps
  F = k·fps − f_alias   otherwise
  ```

  Equivalently, among `{k·fps + f_alias, k·fps − f_alias}`, pick the one closest to f_prior.

- **C. Candidates inside a prior band.** List every `m·fps ± f_alias` and keep those inside `[f_prior(1−w), f_prior(1+w)]`.
  - Here the prior was centred exactly on the true frequency, so these are **best-case** numbers. A real, off-centre prior does worse.
  - Unique and correct with oracle detection: **60 %** at ±10 %, 32 % at ±20 %, 7 % at ±50 %.
  - Average number of candidates: 1.1 / 1.9 / 4.3.
  - Usable only if you know the frequency to about ±10 %. The window must be narrower than fps/2 relative to f.
- **D. Multi-rate (no prior needed).** Film the same vibration at two frame rates. Keep the f whose folds match a peak at *every* rate.
  - On this dataset's rate sets (31.25 / 62.5 / 125, 55 / 110 / 220, 50 / 125) it is **highly ambiguous**: 460 candidates for 76 true tones, even with oracle detection.
  - The reason is that these rates are integer multiples, so `f` and `f + 125 Hz` look identical at all of them.
  - With **non-harmonic** rates the ambiguity collapses. Oracle, 0–500 Hz, 14 tones (steel rod, printer bed, MIDI):

    | frame rates | candidates for 14 true tones |
    |:--|--:|
    | 31.25 / 62.5 / 125 | 112 |
    | 50 / 125 | 56 |
    | 55 / 110 / 220 | 61 |
    | 60 / 61 | 28 |
    | 97 / 125 | 18 |
    | 118 / 125 | 18 |
    | **120 / 125** | **17** |

    For a single tone, rates whose least common multiple exceeds the frequency range give a unique answer. This is the Chinese-remainder idea.
  - On real detections D still suffers from flicker and missed peaks: signed flow recovered 20 tones in 185 candidates.

### 4.4 Recommended way to recover the true frequency

1. **Measure the alias correctly first.**
   - Use signed flow (or its first principal component), search only inside [fl, fh], and interpolate the peak.
   - Drop the first ~1 s (filter startup).
   - Notch out lamp-flicker aliases (`fold(100, 120, 200, 240 Hz)`).
2. **Convert with the ± formula.** Use `F = k·fps ± f_alias`, with k and the sign taken from a rough prior: the design value, a theory estimate, or a cheap accelerometer or microphone.
3. **Without a prior,** record a second video at a **non-harmonic** frame rate (e.g. 120 and 125 fps, or 240 and 250) and intersect the candidate sets (method D).
4. **Reject ill-posed cases.** If the alias is within ~2 bins of 0 or of Nyquist, report it as ambiguous instead of giving a number.

## 5. Parameter tuning

**Setup:** a one-factor sweep on 28 videos.
- 20 synthetic: medium global and rolling, below and above, plus hard global above, lossless and H.264.
- 8 real: printer_bed 125 / 250, steel rod 125 / 62.5, Chips2 110, Plant rolling 220, Lado 20 Hz, CAMELOT 13.
- Every setting runs the app's full pipeline, and results are scored on the magnified video.

| setting | app | app ÷ 2 | signed | signed top-3 | signed on hard synthetic (4) | signed on real (8) |
|:--|--:|--:|--:|--:|--:|--:|
| baseline: alpha 100, wide band, 512 px | 0 | 21 | 50 | 61 | 0 of 4 | 2 of 8 |
| **alpha 20** | 4 | 21 | **61** | 68 | **3 of 4** | 2 of 8 |
| alpha 50 | 4 | 21 | 50 | 54 | 0 of 4 | 2 of 8 |
| band ±20 % around the target (needs GT) | 0 | 21 | **61** | **79** | 1 of 4 (H.264 copies: 2 of 4) | 2 of 8 |
| max_dim 256 (rods → 256 × 10 px) | 0 | 21 | 46 | 68 | 0 of 4 | 1 of 8 |
| *reference: signed flow on the raw (unmagnified) video* | – | – | *79* | – | *4 of 4* | *3 of 8* |

The last two columns are small samples; treat them as direction, not rates.

**Findings:**
- **No parameter setting fixes the app's own number.** The app peak stays at 0–4 % because the error is in *how* the frequency is read, not in the magnification settings.
- **Lower alpha helps.**
  - Alpha 20 beats alpha 100 (61 % vs 50 %).
  - On hard synthetic clips it recovers 3 of 4 instead of 0 of 4: a high alpha amplifies noise and compression artefacts more than the sub-pixel motion.
  - Medium clips are 100 % at every alpha.
- **A narrow band helps only if you already know where to look:** 61 % vs 50 %, and 79 % in the top 3. It is useful after a first estimate, e.g. to confirm a suspected alias.
- **Downscaling to 256 px hurts real videos** (25 → 12 %). Fine texture carries the small motions.
- **The raw video beats every magnified setting** (79 % on this subset). For *measuring* frequency, measure on the original video. Magnification is for *seeing* the motion.

**Match-tolerance sensitivity** (all 145 videos):

| tolerance | app | app ÷ 2 | signed (mag) | signed (raw) |
|:--|--:|--:|--:|--:|
| 1 % | 1 | 14 | 34 | 48 |
| **3 % (used)** | 3 | 17 | 39 | 57 |
| 5 % | 5 | 19 | 40 | 62 |
| 10 % | 7 | 20 | 47 | 66 |

The ranking does not depend on the tolerance.

## 6. Code problems this benchmark confirmed

The full list, with fixes, is in [CODE_REVIEW.md](CODE_REVIEW.md). These show up in the data:

| # | problem | evidence here |
|:--|:--|:--|
| 1 | Band filter cutoffs are half the slider values | the harness had to pass 2× fl/fh to get the intended band |
| 3 | FFT of the flow magnitude, so the peak is at about 2f | synthetic app peaks are exactly fold(2f); app matches 2–3 % |
| 4 | Filter starts from zero, giving a startup flash | still video changes by up to 232/255 levels for about 1 s; real app peaks at the lowest bin in 58 % of videos |
| 5 | Argmax over the whole spectrum, not [fl, fh] | lowest-bin and flicker peaks win |
| H.264 crf 23 output | magnified output is lossy | hard synthetic: 100 % (raw) → 12 % (magnified) |

Not exercised by the benchmark, but confirmed separately: #2 (fh ≥ fps crashes `butter`; the fh slider goes to 30 Hz while CAMELOT is 25 fps) and #8 (λc has no effect).

## 7. Caveats

- "Real" GT quality varies:
  - **printer_bed** and **visualmic** are measured.
  - **Rods** come from beam theory (about ±5 %, clamp not rigid).
  - **CAMELOT** is the bare-frame GT used on mass-loaded clips.
  - **Tree sway** uses an accelerometer on a tree that is not always the one in the ROI.
  - **Lado** files are already magnified outputs.
- "Matches any GT tone" is lenient on clips with many tones. Compare against the **chance** column.
- **The band used here cannot be set in the app.**
  - The harness used an effective band up to 0.49·fps.
  - In the UI, fh tops out at 30 Hz, which is 15 Hz effective after the halving bug. So nothing above ~15 Hz is magnified at all: the printer bed, rods, Visual Mic and Lado frequencies are out of reach.
  - The "app" column is therefore *better* than what a user gets from the sliders.
- One fixed ROI per real source; better ROIs (e.g. the rod tip only) would raise the real scores.
- The two 2200 fps Visual Mic recordings use a 4 s window; everything else is full length.
- Above-Nyquist scoring uses the GT tone nearest to the detected peak. "Alias detected" means within max(3 %, 2 bins).
  Some of the 32 signed-flow alias detections are probably coincidences:
  - copper 176.39 Hz → 50.86 Hz at 125 fps sits on the rig's known ~51 Hz line;
  - steel 248.08 Hz → 1.83 Hz is close to DC.
  The formula percentages that use real detections are therefore optimistic. The oracle row is the clean measure of the formula itself.

## 8. Files

| file | content |
|:--|:--|
| `results.csv` | one row per video: fps, ROI, band, expected aliases, app / app÷2 / signed peaks (magnified and raw), errors, match flags, chance, flicker flags |
| `formula_results.csv` | one row per above-Nyquist tone × input: k, side, A / B / C results |
| `multirate_results.csv` | method D per source group |
| `tuning_results.csv` | parameter sweep |
| `CODE_REVIEW.md` | code problems and fixes |
| `_runs/`, `visualmic_trimmed/`, `rerun/` | raw run outputs merged into `results.csv` |

**Reproduce:**
```bash
.venv/bin/python dataset_tools/run_benchmark.py run
.venv/bin/python dataset_tools/run_benchmark.py tune
.venv/bin/python dataset_tools/summarize.py
```

## 9. After the direction fix (all 74 below-Nyquist videos)

`analyze_vibration` now projects the mean (dx, dy) flow onto its main axis instead of taking `|flow|`, so the motion keeps its sign and the 2x artifact is gone (`test_analyze_vibration.py` passes for horizontal, vertical and diagonal motion with both methods). Results: `after_direction_fix/results_combined.csv`.

| app's own peak matches GT | before | after |
|:--|--:|--:|
| magnified video (what the app shows) | 4% | **45%** |
| raw video | 3% | **57%** |
| chance | 7% | 7% |

| group | magnified before → after | raw before → after |
|:--|:--|:--|
| synthetic global (16) | 6% → 50% | 6% → 88% |
| synthetic rolling (16) | 6% → 50% | 0% → 88% |
| real global (13) | 8% → 54% | 8% → 54% |
| real rolling (29) | 0% → 34% | 0% → 24% |

- 31 videos went from wrong to right. Only the aluminium rod went from right to wrong: it now reads 120.0 Hz against the 126.2 Hz mode, about 5% off. Its old match at 240 Hz was the 2x artifact landing on the 247 Hz mode.
- Examples: Lado shaker 20 → 19.97 Hz and 50 → 49.98 Hz (previously 40.04 and 100.05). The printer videos now read 101–113 Hz instead of 0.5 Hz drift.
- The app's peak now matches the signed-flow estimator. The remaining misses are the same as in sections 3–4: H.264 loss on hard clips, multi-tone and flicker in CAMELOT and the trees, and the 70 Hz shaker dominated by the rig's own 28.7 Hz.
- The first attempt at this re-run was cut short when the drive dropped out with I/O errors. All 74 videos were then re-run in full, and frame counts match the original run.
