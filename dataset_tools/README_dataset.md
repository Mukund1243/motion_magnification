# Motion magnification benchmark

Videos for testing motion magnification and vibration-frequency estimation, all with ground truth (GT).
They are sorted along three axes:
- **Shutter:** global or rolling.
- **Sampling:** below Nyquist (f < fps/2) or above it, where the frequency aliases.
- **Difficulty:** easy, medium or hard.

Built with the scripts in the `motion_magnification` repo, `dataset_tools/`.

## Layout
```
index.csv                         one row per video: true fps, shutter, regime, tier, GT type/quality/path, f_gt, f_alias,
                                  and (synthetic) the frequency found by signed optical flow and by the app
synthetic/{easy,medium,hard}/{global,rolling}/{below,above}/   generated, exact GT (<clip>.json)
real/global_shutter/below_nyquist/<source>/                     high-speed and sensor-instrumented recordings
real/global_shutter/above_nyquist/<source>/                     high-speed clips decimated in time (derive.py)
real/rolling_shutter/below_nyquist/<source>/                    consumer CMOS cameras (camelot, tree_sway) + rolling re-samples
real/rolling_shutter/above_nyquist/<source>/                    Visual Microphone KitKat clips + rolling re-samples (derive.py)
demo_no_gt/<source>/                                            classic demo clips; only the authors' filter band is known
_logs/                                                          download / generation logs
```
There are no symlinks, because exFAT has none. Each file lives in one folder; filter `index.csv` for other views.

## Ground-truth quality (`gt_quality` column)
| value | meaning | sources |
|---|---|---|
| exact | Frequency, amplitude and timing set by the generator | `synthetic/` |
| measured | Physical sensor or the exact excitation signal | printer_bed (force + acceleration, 25.6 kHz), visualmic (played audio), camelot, tree_sway |
| derived | Computed, not measured | vibrometry_rods (beam theory from `rod_properties.xlsx`), decimated or rolling clips (inherit their source's GT; frequency folded exactly) |
| known excitation | Shaker sine frequency only | lado_roige_shaker (files are already-magnified outputs) |
| none | Filter band or mode videos only | demo_no_gt, dmd_structures |

## Rules for using it
- **Aliasing:** a frequency f sampled at fps appears at `f_alias = |f - fps*round(f/fps)|`.
- **Rolling shutter:** row r of frame n is sampled at `t = n/fps + r*t_line`. `t_line` is in each clip's JSON (30 µs for synthetic clips).
- **Use `true_fps`, not the header fps.** Several MIT demo clips say 30 fps but were shot at 600 (guitar), 300 (camera), 500 (eye), 1900 (throat) or 400 (car_engine) fps.
  The Lado-Roigé shaker clips say 25 fps but were shot at 800 fps (measured: 20 and 50 Hz peak at 0.0250 and 0.0625 cycles/frame).
- **Derived clips** (`*_global_fpsN.avi`, `*_rolling_fpsN.avi`) come from one high-speed source via `derive.py`; their JSON gives the
  source, the GT location (`gt_reference`, relative to the dataset root), the decimation factor, `t_line` and `row_time_quantum_s`. Rolling re-samples can only place a row at a source frame, so row
  times snap to 1/source_fps (1 ms for printer_bed: a 3.6–11.5 ms readout becomes 4–12 steps).
- **Synthetic motion:** a textured plate moves horizontally by `d(t) = Σ A_i sin(2π f_i t + φ_i)`; the ROI is in the JSON.
  - easy: 1–2 px, clean.
  - medium: 0.1–0.5 px, noise, two tones.
  - hard: 0.01–0.05 px, low texture, noise, drift, plus an H.264 copy.
- **Synthetic files:** FFV1 lossless 8-bit gray AVI. H.264 would destroy sub-pixel motion, so it is used only for the `_h264` copies.

## Known issue with the app's `analyze_vibration`
It FFTs the **magnitude** of the optical flow, which is a rectified signal, so its peak lands at **2×** the vibration
frequency, folded again at Nyquist. Example: a 3 Hz vibration comes out as 6.02 Hz. On the synthetic set it is right in
1 of 64 clips, while the signed horizontal flow is right in 63 of 64. Use the signed flow, or halve the result when
2f is below Nyquist.

## Notes per source
- **printer_bed** (Photron FASTCAM SA-Z, global shutter, 1000 fps, 384×384, 2 views × 2 s). The sensors (25.6 kHz, `measured_signals/*.hdf5`)
  show modes at ~104, ~116 and ~192 Hz; the video shows ~104 and ~113 Hz. Mean motion is only ~0.003 px/frame, so it is filed as *hard*.
  Each derived clip's JSON lists `f_hz` and its exact `f_alias_hz`: at 250 fps the first two stay below Nyquist (192 → 58 Hz);
  at 125 fps they fold to 21/9/58 Hz, and at 50 fps to 4/16/8 Hz. Decimating also reveals a slow ~6.5 Hz x-motion.
  Ignore the `.pkl` copies of the signals (unpickling runs code); the `.hdf5` files hold the same data.
- **lado_roige_shaker:** the 70 Hz clip is dominated by a ~28.7 Hz component of the rig; 70 Hz is only its third peak.
- **camelot** (Canon EOS 1100D, 1280×720 at 25 fps, rolling shutter). The bare frame's modes from the 200 Hz sensors are ~3.1, 7.8, 13.7 and
  30.5 Hz (added masses shift them, e.g. 3.9/11.9/23.5 Hz). The first two are below the 12.5 Hz Nyquist and the others alias, so these
  clips span both regimes. The full-frame flow sees only slow drift, so use an ROI on the structure.
- **visualmic** (Phantom high-speed, MJPEG AVI, Chips2 is 704×400; header says 30 fps, true 2200 or 20000). Mary_MIDI clips (Chips2, Plant)
  play six notes, measured from `-input.wav`: 164.9, 195.9, 261.8, 293.8, 330.3, 391.8 Hz. Mary_Had clips are speech, so they get only a band.
  Derived clips at 220/110/55 fps (2200 source) and 200/50 fps (20000 source) all alias the notes and sit in `above_nyquist`.
- **vibrometry_rods** (Phantom, 2500 fps, 2016×80 Bayer strip, ~17 s, loudspeaker ramp). `f_gt_hz` is cantilever modes 1–5 from
  Euler–Bernoulli theory (22 in free length, 1/8 in diameter, E and density from `rod_properties.xlsx`), e.g. steel 7.2/45.2/126.6/248/410 Hz.
  Diameter tolerance gives about ±5 %, and a real clamp is not perfectly rigid, so trust the mode ratios more than absolute values.
  Derived clips at 125/62.5/31.25 fps fold the higher modes and sit in `above_nyquist`; mode 1 stays below Nyquist in all of them.
  Checked on the 125 fps clips (signed vertical flow): mode 1 measured steel 6.85, aluminum 6.9, brass 4.75, copper 5.05 Hz and
  mode 2 steel 43.1, aluminum 43.3, brass 30.3 Hz, all within 5 % of theory. Every rod clip also shows a ~51 Hz peak (at 125 fps)
  that is not a rod mode (rig or lighting); ignore it.
- **tree_sway** (GoPro HERO4, iPhone, iCatch camcorder, all rolling shutter). Each clip's GT is the accelerometer sway frequency in the
  `*_sway*.csv` next to it (0.2–0.7 Hz); manitou clips show two trees.

## Sources and licenses
- **Visual Microphone** (Davis et al., SIGGRAPH 2014), data.csail.mit.edu/vidmag/VisualMic: MIT research use, patent pending.
- **Visual Vibrometry rods** (Davis et al., CVPR 2015), visualvibrometry.com: 22-inch steel, aluminum, copper and brass (the four rods with measured material properties).
- **Printer-bed modal dataset**, Zenodo 21476609 (CC BY 4.0).
- **CAMELOT SHM benchmark**, Zenodo 10412857 (CC BY 4.0).
- **Tree sway** (Ammatelli), Zenodo 7988227, 7988211 and 14977623 (CC BY 4.0).
- **Lado-Roigé et al.** shaker videos, Mendeley t8chgd4dy6 (CC BY 4.0).
- **Motion Magnification by DMD**, Zenodo 18021913 (CC BY 4.0).
- **Demos:** MIT EVM (Wu 2012), phase-based (Wadhwa 2013), Riesz pyramid (Wadhwa 2014), acceleration magnification (Zhang 2017).
- **Not included** (could be added later): deep_motion_mag synthetic training set (84 GB), the other 8 rods, fabrics,
  rolling-shutter correction sets (Fastec-RS, Carla-RS, BS-RSC), event-camera sets.
