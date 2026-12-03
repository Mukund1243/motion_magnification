# Code review: `magnify.py` and `app.py`

The review was read-only and did not edit `app.py` or `magnify.py`. Small scripts in `.venv` checked the claims marked "Verified"; the others come from reading the code.
The benchmark (`REPORT.md`) shows which of these problems affect the measured frequencies.

## Critical / high: the reported frequency can be wrong

1. **The band filter cuts off at half of what you set** (`magnify.py:47-48`)
   - `signal.butter(1, fl / samplingRate)` treats `Wn` as a fraction of Nyquist, so the real cutoffs are `fl/2` and `fh/2`.
   - Verified: with fh = 14 Hz at 30 fps, the -3 dB point is at 7.00 Hz.
   - Fix: `butter(1, [fl, fh], 'bandpass', fs=fps)`.
2. **`fh ≥ fps` crashes, and `fl ≥ fh` is accepted silently** (`magnify.py:48`, `app.py:340-342`)
   - The fh slider goes to 30 Hz. On a 24–25 fps video, `butter` raises "0 < Wn < 1".
   - fl = 5, fh = 2 inverts the band with no error.
   - Fix: validate `0 < fl < fh < fps/2` in the UI.
3. **The graph's peak sits at about 2× the vibration frequency** (`magnify.py:583`)
   - The FFT runs on the flow *magnitude*, which is a rectified signal.
   - Verified: a 4 Hz sine gives a peak at 8.0 Hz.
   - Fix: use the signed mean flow, or its first principal component.
4. **Startup transient: the temporal filter starts from zero** (`magnify.py:68-69, 112-122`)
   - The first frame enters as a step from 0.
   - Verified: a completely still video comes out of `Magnify` (alpha 100, band 1–14) changed by up to **232/255 grey levels at frames 1–15**, 122 at frame 30, and 8 at frame 60.
   - This fake motion goes into the analysed video and can win the argmax at low frequency.
   - Fix: set `lowpass1` and `lowpass2` to the first frame's pyramid, and/or skip the first ~1/fl seconds in the analysis.
5. **The dominant frequency is the argmax over the whole spectrum** (`magnify.py:609-626`)
   - It is not limited to [fl, fh] and has no peak interpolation, so the resolution is fps/N.
   - Drift and shake win the argmax. A flat ROI reports the lowest bin with 0 amplitude, and there is no warning.
   - Fix: search only in [fl, fh], add zero-padding or parabolic interpolation, and return NaN plus a warning for a zero signal.
6. **The FPS silently falls back to 30** (`app.py:437-456`; not verified on this build)
   - If OpenCV cannot read the fps (some HEVC, MKV or VFR files), every frequency is scaled by true_fps/30.
   - Fix: read `avg_frame_rate` with ffprobe, and warn when it is missing or implausible.
7. **The HEVC transcode has no `-fps_mode passthrough`** (`magnify.py:304-318`; not verified)
   - VFR or slow-motion iPhone clips can get duplicated frames, which add zero-flow samples and comb lines in the spectrum.

## Medium

8. **`lambda_c` has no effect in "auto" mode** (`magnify.py:79-83`)
   - The code uses `(w²+h²)/3`, while the reference uses `sqrt(w²+h²)/3`.
   - Verified: `lambd/delta/8` is about 10⁵, far above alpha, so every level gets the full alpha whatever the slider says.
9. **1–2 pyramid levels do nothing** (`magnify.py:134-135`): level 0 and the top level are both zeroed, so the output is identical to the input. Verified.
10. **Lucas-Kanade never re-detects points**: lost points leave steps in the mean, a stale `p0` is reused, and an ROI without corners gives an all-zero signal with no error.
11. **Progress callbacks divide by `total_frames`**: a frame count of 0 or less (some MKV/AVI/VFR files) raises `ZeroDivisionError`.
12. **ffmpeg errors are reported badly**: a `BrokenPipeError` hides ffmpeg's stderr, and the process is not waited on after an exception.
13. **Temp files leak** (`app.py:396/425/516`): the upload, preview and output are never deleted, and `tempfile.mktemp` is race-prone.
14. **The upload cache is keyed by filename only** (`app.py:393`): a new file with the same name reuses the old video.
15. **Results go stale**: changing the optical-flow method or the sliders leaves the old spectrum or video on screen (`app.py:1003`).
16. **Colour**: the pyramid runs on raw BGR with alpha up to 200 and no YIQ chroma attenuation, which causes colour noise and clipping (harmonics).
17. **`_ensure_ffmpeg` downloads an unpinned `latest` binary** into world-writable `/tmp` with no checksum. On macOS it fetches a Linux build.
18. **Memory**: the whole upload and the magnified MP4 are kept in RAM and `session_state`, and re-sent on every rerun.

## Low

19. The ROI resize handle uses `hitTest(dragStart)` on the moving box (`app.py:858`). The ROI-to-video coordinate mapping itself is correct.
20. The FPS override slider rescales every frequency without saying so.
21. A video with 2 frames or fewer raises `ValueError` or reports 0 Hz.
22. The "Amplitude … px" label is wrong: the value is the windowed, N-scaled velocity, not displacement.

## Checked and fine

- Rotation handling (no double rotation with cv2 4.11).
- The filter recursion and its sign.
- The ROI mapping to the magnified video's resolution.
