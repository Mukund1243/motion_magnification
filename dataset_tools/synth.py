"""Synthetic vibration clips with exact ground truth.

Grid: tier (easy/medium/hard) x shutter (global/rolling) x regime (below/above Nyquist)
      x frequency ratio x fps.  Every clip: <name>.avi (lossless FFV1, 8-bit gray) + <name>.json.
Hard clips also get an H.264 copy (<name>_h264.mp4), since real footage is compressed.

Motion model: a textured plate in front of a static textured background moves horizontally by
    d(t) = sum_i A_i * sin(2*pi*f_i*t + phi_i)
Global shutter: every row sampled at t = n/fps.  Rolling shutter: row r at t = n/fps + r*t_line.
Sub-pixel shifts use a per-row Fourier phase shift, so the motion is exact (no interpolation error).
Exposure is instantaneous (no motion blur) - ponytail: add box-integration over exposure if needed.

Run:  python3 synth.py OUT_DIR          (build the whole set)
      python3 synth.py --selftest       (one easy clip in a temp dir, checks recovered frequency)
"""
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

H, W = 240, 320
DURATION_S = 10.0
T_LINE_S = 30e-6               # typical phone sensor row time (plan); readout = H * T_LINE_S = 7.2 ms
FPS_LIST = (30.0, 120.0)
RATIOS = {"below": (0.2, 0.8), "above": (1.3, 3.7)}   # f / (fps/2)
PLATE = (60, 180, 80, 240)     # y0, y1, x0, x1 of the vibrating plate
ROI = (100, 80, 120, 80)       # x, y, w, h inside the plate (format of magnify.analyze_vibration)

TIERS = {
    #          amp px range   noise sigma (8-bit)  texture   n_freq  drift px  h264 copy
    "easy":   dict(amp=(1.0, 2.0), noise=0.0, texture="strong", n_freq=1, drift=0.0, h264=False),
    "medium": dict(amp=(0.1, 0.5), noise=2.0, texture="natural", n_freq=2, drift=0.0, h264=False),
    "hard":   dict(amp=(0.01, 0.05), noise=4.0, texture="weak", n_freq=2, drift=0.3, h264=True),
}


@dataclass
class ClipGT:
    name: str
    tier: str
    shutter: str
    regime: str
    fps: float
    n_frames: int
    width: int
    height: int
    t_line_s: float
    readout_s: float
    freq_ratio_of_nyquist: float
    f_hz: list
    amp_px: list
    phase_rad: list
    f_alias_hz: list = field(default_factory=list)
    direction: str = "horizontal (+x)"
    noise_sigma_8bit: float = 0.0
    texture: str = ""
    drift_px_total: float = 0.0
    plate_y0_y1_x0_x1: tuple = PLATE
    roi_x_y_w_h: tuple = ROI
    seed: int = 0
    gt_quality: str = "exact"
    notes: str = "d(t)=sum A_i sin(2 pi f_i t + phi_i); rolling row r sampled at t=n/fps + r*t_line"


def alias(f, fps):
    """Frequency observed after sampling f at fps (folded into [0, fps/2])."""
    return abs(f - fps * round(f / fps))


def texture(kind, rng, shape):
    """strong: high-contrast blobs; natural: 1/f noise; weak: faint 1/f noise on a gradient."""
    hgt, wid = shape
    fy = np.fft.fftfreq(hgt)[:, None]
    fx = np.fft.fftfreq(wid)[None, :]
    radius = np.sqrt(fx ** 2 + fy ** 2)
    radius[0, 0] = 1.0
    spectrum = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / radius
    img = np.real(np.fft.ifft2(spectrum))
    img = (img - img.mean()) / img.std()
    if kind == "strong":
        return np.clip(128 + 90 * np.tanh(1.5 * img), 0, 255)
    if kind == "natural":
        return np.clip(128 + 40 * img, 0, 255)
    ramp = np.linspace(100, 150, wid)[None, :]
    return np.clip(ramp + 6 * img, 0, 255)


def row_shift(layer, shifts):
    """Shift each row of `layer` right by shifts[r] pixels (sub-pixel, Fourier)."""
    k = np.fft.fftfreq(layer.shape[1])[None, :]
    phase = np.exp(-2j * np.pi * k * shifts[:, None])
    return np.real(np.fft.ifft(np.fft.fft(layer, axis=1) * phase, axis=1))


def render(gt, rng):
    tier = TIERS[gt.tier]
    background = texture(tier["texture"], rng, (H, W))
    plate = np.zeros((H, W))
    alpha = np.zeros((H, W))
    y0, y1, x0, x1 = PLATE
    plate[y0:y1, x0:x1] = texture(tier["texture"], rng, (y1 - y0, x1 - x0))
    alpha[y0:y1, x0:x1] = 1.0
    row_t = np.arange(H) * gt.t_line_s
    for n in range(gt.n_frames):
        t = n / gt.fps + row_t
        d = sum(a * np.sin(2 * np.pi * f * t + p) for f, a, p in zip(gt.f_hz, gt.amp_px, gt.phase_rad))
        d = d + gt.drift_px_total * n / gt.n_frames
        a_s = np.clip(row_shift(alpha, d), 0, 1)
        frame = background * (1 - a_s) + row_shift(plate * alpha, d)
        if gt.noise_sigma_8bit:
            frame = frame + rng.normal(0, gt.noise_sigma_8bit, frame.shape)
        yield np.clip(np.rint(frame), 0, 255).astype(np.uint8)


def encode(frames, fps, path, codec_args):
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
           "-s", f"{W}x{H}", "-r", repr(fps), "-i", "-", *codec_args, str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")


FFV1 = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "gray"]
H264 = ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p"]


def make_gt(tier, shutter, regime, ratio, fps, seed):
    rng = np.random.default_rng(seed)
    cfg = TIERS[tier]
    f1 = ratio * fps / 2
    # second tone: 0.55x the first, half amplitude (kept off the first tone's alias)
    f_list = [f1] if cfg["n_freq"] == 1 else [f1, 0.55 * f1]
    a1 = float(rng.uniform(*cfg["amp"]))
    amps = [a1] if cfg["n_freq"] == 1 else [a1, a1 / 2]
    t_line = T_LINE_S if shutter == "rolling" else 0.0
    name = f"{tier}_{shutter}_{regime}_r{ratio:.1f}_fps{int(fps)}"
    return ClipGT(
        name=name, tier=tier, shutter=shutter, regime=regime, fps=fps,
        n_frames=int(DURATION_S * fps), width=W, height=H, t_line_s=t_line, readout_s=t_line * H,
        freq_ratio_of_nyquist=ratio, f_hz=[round(f, 6) for f in f_list], amp_px=amps,
        phase_rad=[float(p) for p in rng.uniform(0, 2 * np.pi, len(f_list))],
        f_alias_hz=[round(alias(f, fps), 6) for f in f_list],
        noise_sigma_8bit=cfg["noise"], texture=cfg["texture"], drift_px_total=cfg["drift"], seed=seed,
    )


def build_clip(gt, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    mkv = out_dir / f"{gt.name}.avi"
    encode(render(gt, np.random.default_rng(gt.seed + 1)), gt.fps, mkv, FFV1)
    if TIERS[gt.tier]["h264"]:
        encode(render(gt, np.random.default_rng(gt.seed + 1)), gt.fps, out_dir / f"{gt.name}_h264.mp4", H264)
    (out_dir / f"{gt.name}.json").write_text(json.dumps(asdict(gt), indent=2))
    return mkv


def all_clips():
    seed = 1000
    for tier in TIERS:
        for shutter in ("global", "rolling"):
            for regime, ratios in RATIOS.items():
                for ratio in ratios:
                    for fps in FPS_LIST:
                        seed += 1
                        yield make_gt(tier, shutter, regime, ratio, fps, seed)


def signed_flow_peak(path, roi, fps):
    """Peak frequency of the mean signed x-flow in the ROI (the true displacement-rate signal)."""
    import cv2
    x, y, w, h = roi
    cap = cv2.VideoCapture(str(path))
    ok, prev = cap.read()
    if not ok:
        raise ValueError(f"cannot read {path}")
    prev = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w]
    signal = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w]
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 13, 3, 5, 1.2, 0)
        signal.append(float(flow[..., 0].mean()))
        prev = cur
    cap.release()
    s = np.asarray(signal) - np.mean(signal)
    power = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    freqs = np.fft.rfftfreq(len(s), 1 / fps)
    return float(freqs[1:][np.argmax(power[1:])]), fps / len(s)


def selftest():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from magnify import analyze_vibration
    with tempfile.TemporaryDirectory() as tmp:
        for regime, ratio in (("below", 0.2), ("above", 1.3)):
            gt = make_gt("easy", "global", regime, ratio, 30.0, seed=7)
            mkv = build_clip(gt, Path(tmp))
            peak, bin_hz = signed_flow_peak(mkv, ROI, gt.fps)
            app = analyze_vibration(str(mkv), ROI, gt.fps)["dominant_hz"]
            print(f"{gt.name}: f={gt.f_hz[0]:.2f}  f_alias={gt.f_alias_hz[0]:.2f}  "
                  f"signed-flow peak={peak:.2f}  app dominant_hz={app:.2f}  (bin {bin_hz:.2f} Hz)")
            assert abs(peak - gt.f_alias_hz[0]) <= 1.5 * bin_hz, "signed flow did not recover f_alias"
    print("selftest OK")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
        sys.exit(0)
    root = Path(sys.argv[1])
    for gt in all_clips():
        out = root / gt.tier / gt.shutter / gt.regime
        if (out / f"{gt.name}.json").exists():
            continue
        build_clip(gt, out)
        print("wrote", out / gt.name, flush=True)
