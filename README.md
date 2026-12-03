# Motion Magnification & Vibration Analysis

See motions too small for the eye, then measure how fast they vibrate.

A Streamlit app that applies **Eulerian video magnification** to an uploaded video, lets you draw a region of interest on the magnified result, and estimates the **dominant vibration frequency** in that region with optical flow + FFT. It comes with a **ground-truth benchmark on 145 videos** (synthetic and real, global and rolling shutter, below and above Nyquist) that measures how well the frequency estimate actually works.

## Features

- **Eulerian motion magnification:** Laplacian pyramid per colour channel, temporal band-pass (Butterworth), spatially attenuated amplification (`alpha`, `lambda_c`) and selectable alpha curves (`flat`, `linear`, `quadratic`, `inverse`, `auto`).
- **Real-world video handling:** HEVC/iPhone input is transcoded with ffmpeg, phone rotation metadata is read with ffprobe and applied exactly once, and an optional resolution cap keeps long clips tractable.
- **Vibration analysis:** draw an ROI on a magnified frame, track it with Farnebäck or Lucas–Kanade optical flow, and get the motion signal, its spectrum and the peak frequency, with the magnified MP4, motion signal and spectrum available as downloads.
- **Direction-aware frequency estimate:** the mean flow `(dx, dy)` is projected onto its principal axis, so horizontal, vertical and diagonal vibrations all keep their sign and the FFT peaks at the true frequency, not at 2×.

## Quick start

```bash
git clone https://github.com/Mukund1243/motion_magnification.git
cd motion_magnification
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

`ffmpeg` and `ffprobe` must be on your `PATH` (macOS: `brew install ffmpeg`). `packages.txt` lists the system libraries for Streamlit Community Cloud.

**Workflow in the app:** upload a video → set alpha, the frequency band (fl, fh) and pyramid levels in the sidebar → **Run Motion Magnification** → draw an ROI on the magnified frame → **Run Vibration Analysis**.

## How it works

```
video ──► Laplacian pyramid (per frame, per channel)
      ──► temporal band-pass [fl, fh] per pyramid level
      ──► amplify by alpha (attenuated at fine scales via lambda_c)
      ──► reconstruct + add back ──► magnified video (H.264)

magnified video + ROI ──► optical flow per frame ──► mean (dx, dy)
                      ──► project onto principal motion axis (SVD)
                      ──► FFT ──► dominant frequency
```

## Benchmark

`dataset_tools/` builds a labelled test set and runs the app's own pipeline (`process_video` → `analyze_vibration`) on every clip. The full write-up is in [`benchmark_results/REPORT.md`](benchmark_results/REPORT.md).

**Dataset:** 145 videos with ground truth, split by shutter (global / rolling), sampling regime (below / above Nyquist) and difficulty.
- Synthetic clips with exact ground truth, from 1–2 px motion down to 0.01–0.05 px with noise, drift and H.264 compression.
- Real recordings: a 3D-printer bed with accelerometer data, vibrometry rods, Visual Microphone clips, a calibrated shaker, the CAMELOT structural frame and swaying trees.

**Effect of the direction fix** (74 below-Nyquist videos; the app's peak matches ground truth within 3 %):

| | before | after |
|:--|--:|--:|
| magnified video (what the app shows) | 4 % | **45 %** |
| raw video | 3 % | **57 %** |
| random-peak chance | 7 % | 7 % |

Example: a 20 Hz and a 50 Hz shaker now read **19.97 Hz** and **49.98 Hz** (previously 40.04 Hz and 100.05 Hz).

**Other findings:**
- **Measure on the original video, magnify to *see*.** Magnification amplifies noise and compression artefacts along with motion. On sub-pixel synthetic clips, signed flow finds the frequency on 100 % of raw videos but only 12 % after magnification at alpha 100. Alpha 20 recovers most of the gap.
- **Lamp flicker looks like vibration.** 120/240 Hz mains flicker in several real datasets is read by optical flow as motion and folds to 5–10 Hz at lower frame rates.
- **Above Nyquist, recovering the true frequency needs a signed fold.** Use `F = k·fps ± f_alias`, not `k·fps + f_alias`: the `+` form is right for only 46 % of 242 aliased tones, the `±` form for 100 %. Filming at two non-harmonic frame rates (e.g. 120 and 125 fps) removes the need to know the frequency in advance.

Reproduce:

```bash
python dataset_tools/run_benchmark.py run
python dataset_tools/run_benchmark.py tune
python dataset_tools/summarize.py
python test_analyze_vibration.py   # synthetic check: reports f, not 2f
```

The video dataset itself (tens of GB) is not in this repo. [`dataset_tools/README_dataset.md`](dataset_tools/README_dataset.md) describes how to download and build it.

## Known limitations

These are documented with fixes in [`benchmark_results/CODE_REVIEW.md`](benchmark_results/CODE_REVIEW.md):
- The temporal filter's effective cutoffs are half the slider values for `fl` and `fh`.
- The filter starts from zero, so the first ~1 s shows a brightness transient.
- The frequency peak is searched over the whole spectrum rather than only inside `[fl, fh]`.

## Repository layout

| path | contents |
|:--|:--|
| `app.py` | Streamlit UI |
| `magnify.py` | magnification (`Magnify`, `process_video`) and vibration analysis (`analyze_vibration`) |
| `test_analyze_vibration.py` | synthetic-video regression test for the frequency estimate |
| `dataset_tools/` | dataset download, synthesis, indexing and benchmark harness |
| `benchmark_results/` | benchmark CSVs, report and code review |

## References

- H.-Y. Wu, M. Rubinstein, E. Shih, J. Guttag, F. Durand, W. T. Freeman. *Eulerian Video Magnification for Revealing Subtle Changes in the World.* SIGGRAPH 2012.
- A. Davis, M. Rubinstein, N. Wadhwa, G. Mysore, F. Durand, W. T. Freeman. *The Visual Microphone: Passive Recovery of Sound from Video.* SIGGRAPH 2014.
