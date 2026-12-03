"""Benchmark the app's pipeline (process_video -> analyze_vibration) on every dataset clip with numeric ground truth.

  python dataset_tools/run_benchmark.py run      [--root DRIVE] [--out DIR] [--work DIR] [--workers N] [--only SUBSTR]
  python dataset_tools/run_benchmark.py tune     (one-factor sweep on a subset -> tuning_results.csv)
  python dataset_tools/run_benchmark.py study    (formula A-D on results.csv -> formula_results.csv, multirate_results.csv)
  python dataset_tools/run_benchmark.py selftest

Per clip: (optional) ffmpeg transcode to lossless FFV1, downscaled to max_dim (also makes .cine readable) ->
app's process_video (magnify) -> app's analyze_vibration (flow-magnitude FFT, what the graph shows) + signed-flow FFT,
on both the magnified video and the raw input. Nothing on the drive is written.
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from magnify import analyze_vibration, process_video  # noqa: E402

DRIVE = Path("/Volumes/Expansion/motion magnification")
GT_OK = {"exact", "measured", "derived", "known excitation"}
MAX_DIM = 512
TOL_REL, TOL_BINS, MIN_TARGET_BINS = 0.03, 2, 3
FH_EFF_OF_FPS = 0.49  # effective upper cutoff we want; app's butter() halves what it is given (see REPORT)
ALPHA, LAMBDA_C = 100, 20  # app defaults

# ROI as fractions (x0, y0, x1, y1) of the frame, picked on a first frame of each real source.
ROI_FRAC = {
    "printer_bed": (0.15, 0.12, 0.85, 0.85),
    "vibrometry_rods": (0.02, 0.10, 0.99, 0.90),
    "visualmic/chips2": (0.10, 0.05, 0.95, 0.95),
    "visualmic/plant": (0.30, 0.00, 0.95, 0.90),
    "visualmic_kitkat": (0.20, 0.05, 0.75, 0.95),
    "lado_roige_shaker": (0.40, 0.00, 1.00, 0.82),   # beam; bottom has a text overlay
    "camelot": (0.36, 0.12, 0.58, 0.80),             # frame structure, excludes the person with the hammer
    "fir_niwot": (0.40, 0.00, 0.85, 0.55),
    "oak_trout_lake": (0.35, 0.10, 0.75, 0.95),
    "pines_manitou": (0.00, 0.35, 1.00, 0.95),
}
MAX_DIM_BY_SOURCE = {"vibrometry_rods": 1024}  # keep the 80-px strip > 32 px tall
TRIM_SECONDS = 4.0  # window for the 2200 fps Visual Mic MIDI sources (chosen by played-audio energy)
SKIP_WORDS = ("speech", "Mary_Had", "Raven", ".mraw")


# ── helpers ──────────────────────────────────────────────────────────────────

def fold(f, fps):
    return abs(f - fps * round(f / fps))


def parse_freqs(text):
    try:
        return [float(v) for v in text.split(";") if v.strip()]
    except ValueError:
        return []


def ffprobe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=width,height,r_frame_rate,nb_read_packets", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den), int(s.get("nb_read_packets") or 0)


def roi_key(rel):
    low = rel.lower()
    for key in ROI_FRAC:
        if all(part in low for part in key.split("/")):
            return key
    return None


def select_rows(root, only=None, regime=None):
    rows = []
    for r in csv.DictReader(open(root / "index.csv")):
        rel = r["path"]
        if r["gt_quality"] not in GT_OK or not parse_freqs(r["f_gt_hz"]):
            continue
        if any(w.lower() in rel.lower() for w in SKIP_WORDS) or rel.startswith("demo_no_gt"):
            continue
        if regime and r["regime"] != regime:
            continue
        if only and not any(o in rel for o in only.split(",")):
            continue
        rows.append(r)
    return rows


def transcode(src, dst, max_dim, frames=None):
    """Lossless FFV1 copy, downscaled so max(w, h) <= max_dim (even dims), any ffmpeg-readable input (.cine too).
    frames=(start, end) keeps only that frame range (frame-based, so a wrong header fps does not matter)."""
    w, h, _, _ = ffprobe(src)
    s = min(1.0, max_dim / max(w, h))
    tw, th = max(2, int(w * s) // 2 * 2), max(2, int(h * s) // 2 * 2)
    vf = f"scale={tw}:{th}:flags=area"
    if frames:
        vf = f"trim=start_frame={frames[0]}:end_frame={frames[1]},setpts=PTS-STARTPTS," + vf
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-an", "-vf", vf,
                    "-c:v", "ffv1", "-pix_fmt", "bgr0", str(dst)], check=True)
    return tw, th


def loudest_window(wav_path, fps, seconds):
    """(start, end) frame range of the `seconds`-long window with the most audio energy in the played signal."""
    from scipy.io import wavfile
    rate, audio = wavfile.read(wav_path)
    audio = audio.astype(float).reshape(len(audio), -1).mean(axis=1)
    hop = rate // 10
    energy = np.convolve(audio ** 2, np.ones(hop), "valid")[::hop]
    span = int(seconds * 10)
    best = int(np.argmax(np.convolve(energy, np.ones(span), "valid"))) if len(energy) > span else 0
    start = int(best / 10 * fps)
    return start, start + int(seconds * fps)


def flow_signals(path, roi):
    """Mean signed x and y Farneback flow in the ROI per frame (same flow params as the app)."""
    x, y, w, h = roi
    cap = cv2.VideoCapture(str(path))
    ok, prev = cap.read()
    if not ok:
        raise ValueError(f"cannot read {path}")
    prev = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w]
    sx, sy = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w]
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 13, 3, 5, 1.2, 0)
        sx.append(float(flow[..., 0].mean()))
        sy.append(float(flow[..., 1].mean()))
        prev = cur
    cap.release()
    return np.asarray(sx), np.asarray(sy)


def spectrum(sig, fps):
    s = sig - sig.mean()
    power = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    return np.fft.rfftfreq(len(s), 1 / fps)[1:], power[1:]


def top_peaks(freqs, power, n=3, min_sep_bins=3):
    order, picked = np.argsort(power)[::-1], []
    for i in order:
        if all(abs(i - j) >= min_sep_bins for j in picked):
            picked.append(i)
        if len(picked) == n:
            break
    return [float(freqs[i]) for i in picked]


def signed_peaks(path, roi, fps):
    """Top-3 peaks of the signed flow on the axis with more motion energy."""
    sx, sy = flow_signals(path, roi)
    axis, sig = ("x", sx) if np.var(sx) >= np.var(sy) else ("y", sy)
    f, p = spectrum(sig, fps)
    return axis, top_peaks(f, p), len(sig)


def score(det, targets, df):
    """Nearest target, error, match flag (|err| <= max(3 %, 2 bins))."""
    if det is None or not targets:
        return None, None, False
    t = min(targets, key=lambda v: abs(v - det))
    return t, det - t, abs(det - t) <= max(TOL_REL * t, TOL_BINS * df)


def chance_fraction(targets, df, nyq):
    """Fraction of (0, nyq] covered by the tolerance windows: what a random peak would hit."""
    spans = sorted((max(0, t - max(TOL_REL * t, TOL_BINS * df)), min(nyq, t + max(TOL_REL * t, TOL_BINS * df)))
                   for t in targets)
    covered, end = 0.0, 0.0
    for a, b in spans:
        a = max(a, end)
        if b > a:
            covered += b - a
            end = b
    return covered / nyq


# ── per-clip job ─────────────────────────────────────────────────────────────

def clip_params(row, root):
    rel = row["path"]
    src = root / rel
    w, h, hdr_fps, n = ffprobe(src)
    fps = float(row["true_fps"]) if row["true_fps"] else hdr_fps
    meta_path = src.with_suffix(".json")
    meta = json.load(open(meta_path)) if rel.startswith("synthetic") and meta_path.exists() else None
    key = roi_key(rel)
    return dict(src=src, w=w, h=h, fps=fps, n=n or int(row["frames"] or 0), meta=meta, key=key,
                max_dim=MAX_DIM_BY_SOURCE.get(key, MAX_DIM))


def run_clip(row, root, work, alpha=ALPHA, band="wide", max_dim=None, keep_video=False):
    t0 = time.time()
    rel = row["path"]
    out = {"path": rel, "source": row["source"], "shutter": row["shutter"], "regime": row["regime"],
           "tier": row["tier"], "gt_quality": row["gt_quality"], "f_gt_hz": row["f_gt_hz"],
           "alpha": alpha, "band": band}
    try:
        p = clip_params(row, root)
        fps, md = p["fps"], max_dim or p["max_dim"]
        stem = rel.replace("/", "__").rsplit(".", 1)[0] + f"__a{alpha}_{band}_{md}"
        inp = p["src"]
        window = None
        wav = p["src"].with_suffix(".wav")
        if (p["key"] or "").startswith("visualmic/") and fps >= 2000 and wav.exists():
            window = loudest_window(wav, fps, TRIM_SECONDS)  # user-approved: 17 s at 2200 fps took ~80 min/clip
        trimmed = max(p["w"], p["h"]) > md or inp.suffix.lower() in (".cine", ".mov") or window is not None
        out["window_frames"] = f"{window[0]}-{window[1]}" if window else ""
        if trimmed:
            inp = work / f"{stem}__in.avi"
            vw, vh = transcode(p["src"], inp, md, window)
            if window:
                p["n"] = window[1] - window[0]
        else:
            vw, vh = p["w"], p["h"]
        if p["meta"]:
            x, y, rw, rh = p["meta"]["roi_x_y_w_h"]
            sc = vw / p["w"]
            frac = (x * sc / vw, y * sc / vh, (x + rw) * sc / vw, (y + rh) * sc / vh)
        else:
            frac = ROI_FRAC.get(p["key"], (0, 0, 1, 1))
        nyq = fps / 2
        gts = parse_freqs(row["f_gt_hz"])
        n_est = p["n"] or 1000
        df = fps / max(n_est - 1, 1)
        targets_all = [fold(f, fps) for f in gts]
        targets = [t for t in targets_all if t >= MIN_TARGET_BINS * df]
        if band == "oracle":  # +-20 % around the targets (best case, needs GT)
            fl_eff, fh_eff = max(0.8 * min(targets), df), min(1.2 * max(targets), FH_EFF_OF_FPS * fps)
        else:
            fl_eff, fh_eff = max(2 * df, 0.02), FH_EFF_OF_FPS * fps
        mag = work / f"{stem}__mag.mp4"
        process_video(str(inp), str(mag), alpha, LAMBDA_C, 2 * fl_eff, 2 * fh_eff, fps, max_dimension=md)
        cap = cv2.VideoCapture(str(mag))
        mw, mh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        def px_roi(W, H):
            x0, y0, x1, y1 = frac
            return (int(x0 * W), int(y0 * H), max(8, int((x1 - x0) * W)), max(8, int((y1 - y0) * H)))

        res = {}
        for tag, path, (W, H) in (("mag", mag, (mw, mh)), ("raw", inp, (vw, vh))):
            roi = px_roi(W, H)
            app = analyze_vibration(str(path), roi, fps)
            axis, peaks, n_sig = signed_peaks(path, roi, fps)
            res[tag] = dict(roi=roi, app=app["dominant_hz"], axis=axis, peaks=peaks, n=n_sig)
        df = fps / res["mag"]["n"]
        targets = [t for t in targets_all if t >= MIN_TARGET_BINS * df]
        dropped = [round(t, 3) for t in targets_all if t < MIN_TARGET_BINS * df]
        out.update(fps=fps, nyquist=nyq, frames_used=res["mag"]["n"] + 1, df_hz=round(df, 4),
                   transcoded=trimmed, size=f"{mw}x{mh}", roi=res["mag"]["roi"],
                   fl_eff=round(fl_eff, 3), fh_eff=round(fh_eff, 3), fl_app_input=round(2 * fl_eff, 3),
                   fh_app_input=round(2 * fh_eff, 3),
                   gt_above_nyquist=";".join(str(f) for f in gts if f > nyq),
                   expected_alias_hz=";".join(f"{t:.3f}" for t in targets),
                   dropped_near_dc=";".join(map(str, dropped)),
                   targets_outside_band=";".join(f"{t:.3f}" for t in targets if not fl_eff <= t <= fh_eff),
                   chance_baseline=round(chance_fraction(targets, df, nyq), 3) if targets else "")
        for tag in ("mag", "raw"):
            r = res[tag]
            app, sig = r["app"], r["peaks"][0] if r["peaks"] else None
            out[f"{tag}_app_peak_hz"] = round(app, 3)
            out[f"{tag}_app_halved_hz"] = round(app / 2, 3)
            out[f"{tag}_signed_peak_hz"] = round(sig, 3) if sig is not None else ""
            out[f"{tag}_signed_top3_hz"] = ";".join(f"{v:.3f}" for v in r["peaks"])
            out[f"{tag}_signed_axis"] = r["axis"]
            for name, det in (("app", app), ("app_halved", app / 2), ("signed", sig)):
                t, err, ok = score(det, targets, df)
                out[f"{tag}_{name}_nearest_target"] = "" if t is None else round(t, 3)
                out[f"{tag}_{name}_err_hz"] = "" if err is None else round(err, 3)
                out[f"{tag}_{name}_err_pct"] = "" if err is None or t == 0 else round(100 * err / t, 2)
                out[f"{tag}_{name}_match"] = ok
            twice = [fold(2 * f, fps) for f in gts]
            out[f"{tag}_app_match_2x_artifact"] = score(app, [t for t in twice if t >= MIN_TARGET_BINS * df], df)[2]
            out[f"{tag}_signed_top3_match"] = any(score(v, targets, df)[2] for v in r["peaks"])
        if not keep_video:
            mag.unlink(missing_ok=True)
            if trimmed:
                inp.unlink(missing_ok=True)
        out["error"] = ""
    except Exception as exc:  # per-clip failure is recorded, not fatal
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
        out["traceback"] = traceback.format_exc()[-800:]
    out["runtime_s"] = round(time.time() - t0, 1)
    return out


# ── drivers ──────────────────────────────────────────────────────────────────

def write_csv(rows, path):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_jobs(jobs, workers, out_csv):
    results = []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(run_clip, *a, **kw): a[0]["path"] for a, kw in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            print(f"[{i}/{len(futs)}] {r['runtime_s']:7.1f}s {r['path'][:80]} "
                  f"app={r.get('mag_app_peak_hz')} signed={r.get('mag_signed_peak_hz')} "
                  f"targets={r.get('expected_alias_hz')} {r['error'][:80]}", flush=True)
            write_csv(sorted(results, key=lambda d: d["path"]), out_csv)  # incremental, survives interruption
    return results


TUNE_SUBSET = ("medium_global_below", "medium_global_above", "medium_rolling_above", "hard_global_above",
               "printer_bed_view0_global_fps125", "printer_bed_view0_global_fps250", "steel_rod_global_fps125",
               "steel_rod_global_fps62.5", "chips2_midi_global_fps110", "plant_midi_rolling_fps220",
               "sine_20hz", "13_RH")
TUNE_GRID = [dict(alpha=20), dict(alpha=50), dict(band="oracle"), dict(max_dim=256)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "tune", "study", "selftest"])
    ap.add_argument("--root", type=Path, default=DRIVE)
    ap.add_argument("--out", type=Path, default=REPO / "benchmark_results")
    ap.add_argument("--work", type=Path, default=Path("/tmp/mm_bench"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only")
    ap.add_argument("--regime", choices=["below", "above"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)
    if a.mode == "study":
        from formula_study import study
        study(a.out)
        return
    rows = select_rows(a.root, a.only, a.regime)
    if a.mode == "selftest":
        rows = [r for r in rows if "easy_global_below_r0.2_fps30" in r["path"] or "easy_global_above_r1.3_fps30" in r["path"]]
        res = [run_clip(r, a.root, a.work) for r in rows]
        for r in res:
            print(r["path"], r["error"], r.get("mag_signed_peak_hz"), r.get("expected_alias_hz"), r.get("mag_signed_match"))
            assert not r["error"] and r["mag_signed_match"] and r["raw_signed_match"], r
        print("selftest OK")
        return
    if a.mode == "run":
        print(f"{len(rows)} clips", flush=True)
        run_jobs([((r, a.root, a.work), {}) for r in rows], a.workers, a.out / "results.csv")
    else:
        subset = [r for r in rows if any(s in r["path"] for s in TUNE_SUBSET)]
        jobs = [((r, a.root, a.work), kw) for r in subset for kw in TUNE_GRID]
        print(f"{len(jobs)} tuning runs on {len(subset)} clips", flush=True)
        run_jobs(jobs, a.workers, a.out / "tuning_results.csv")


if __name__ == "__main__":
    main()
