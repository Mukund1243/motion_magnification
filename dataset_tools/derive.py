"""Derive lower-fps (above-Nyquist) and rolling-shutter clips from one high-speed global-shutter source.

One sequential pass over the source feeds every output (the source files are ~14 GB on a USB disk).
  decimate k : output frame n = source frame n*k              -> fps_out = F_hs / k, exact timing
  rolling  k : output frame n, row r = source frame round((n/fps_out + r*t_line) * F_hs)
               t_line = min(30 us, 0.9 / (fps_out * H)) so the readout fits inside one frame period
Any ground-truth frequency f of the source appears in an output at alias(f, fps_out) = |f - fps_out*round(f/fps_out)|.

Usage:
  python derive.py SRC --fps 2200 --out DIR --name chips1 --decimate 10 20 40 80 --rolling 10 40 \
      --gt-ref ../below_nyquist/visualmic/Chips1-...-input.wav --gt-quality measured
"""
import argparse
import json
import math
import subprocess
from collections import deque
from fractions import Fraction
from pathlib import Path

import numpy as np

T_LINE_MAX_S = 30e-6
FFV1 = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "gray"]


def probe_size(src):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", str(src)],
                         capture_output=True, text=True, check=True).stdout
    w, h = (int(v) for v in out.strip().split(",")[:2])
    return w, h


def frames_ffmpeg(src):
    """Yield gray uint8 frames of any ffmpeg-readable file (.avi, .cine, .mp4)."""
    w, h = probe_size(src)
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(src), "-fps_mode", "passthrough", "-f", "rawvideo",
                             "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE, bufsize=w * h * 8)
    n_bytes = w * h
    while True:
        buf = proc.stdout.read(n_bytes)
        if len(buf) < n_bytes:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w)
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg could not decode {src}")


def frames_mraw(src):
    """Photron .mraw via pyMRAW (needs the matching .cihx next to it); scaled to 8-bit."""
    import pyMRAW
    cih = Path(src).with_suffix(".cihx")
    if not cih.exists():
        cih = Path(src).with_suffix(".cih")
    video, info = pyMRAW.load_video(str(cih))
    peak = float(2 ** int(info["Color Bit"]) - 1)   # stored depth; "EffectiveBit Depth" is the sensor's (12 vs 8 stored)
    for frame in video:
        yield np.clip(np.rint(frame * (255.0 / peak)), 0, 255).astype(np.uint8)


class Writer:
    def __init__(self, path, fps_frac, w, h):
        self.path = path
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
               "-s", f"{w}x{h}", "-r", f"{fps_frac.numerator}/{fps_frac.denominator}", "-i", "-",
               *FFV1, str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.count = 0

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.count += 1

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}")


def alias(f, fps):
    return abs(f - fps * round(f / fps))


def rolling_rows(fps_out, f_hs, h):
    """Per-row source-frame offset (in source frames) and the t_line used."""
    t_line = min(T_LINE_MAX_S, 0.9 / (fps_out * h))
    offsets = np.rint(np.arange(h) * t_line * f_hs).astype(int)
    return offsets, t_line


def derive(args):
    src = Path(args.src)
    f_hs = Fraction(args.fps).limit_denominator(1000)
    reader = frames_mraw(src) if src.suffix.lower() == ".mraw" else frames_ffmpeg(src)
    first = next(reader)
    h, w = first.shape
    outs = {"global": Path(args.out), "rolling": Path(getattr(args, "out_rolling", None) or args.out)}
    for d in outs.values():
        d.mkdir(parents=True, exist_ok=True)

    jobs = []  # (kind, k, writer, offsets, t_line, meta_path)
    for kind, factors in (("global", args.decimate), ("rolling", args.rolling)):
        for k in factors:
            fps_out = f_hs / k
            stem = f"{args.name}_{kind}_fps{float(fps_out):g}"
            writer = Writer(outs[kind] / f"{stem}.avi", fps_out, w, h)
            offsets, t_line = (rolling_rows(float(fps_out), float(f_hs), h) if kind == "rolling"
                               else (np.zeros(h, int), 0.0))
            jobs.append(dict(kind=kind, k=k, fps=fps_out, writer=writer, offsets=offsets,
                             t_line=t_line, stem=stem, out=outs[kind]))

    depth = 1 + max(int(j["offsets"].max()) for j in jobs)
    ring = deque(maxlen=depth)      # ring[-1] is source frame i
    rows = np.arange(h)
    i = -1
    for frame in _chain(first, reader):
        i += 1
        ring.append(frame)
        for j in jobs:
            span = int(j["offsets"].max())
            start = i - span          # output frame n starts at source frame n*k
            if start < 0 or start % j["k"]:
                continue
            if span == 0:
                j["writer"].write(frame)
                continue
            # row r comes from source frame start + offsets[r] == ring[-1 - (span - offsets[r])]
            stack = np.stack([ring[len(ring) - 1 - (span - o)] for o in range(span + 1)])
            j["writer"].write(stack[j["offsets"], rows, :])

    for j in jobs:
        j["writer"].close()
        meta = dict(
            name=j["stem"], derived_from=str(src.name), source_fps=float(f_hs), decimation_factor=j["k"],
            fps=float(j["fps"]), nyquist_hz=float(j["fps"]) / 2, shutter=j["kind"],
            t_line_s=j["t_line"], readout_s=j["t_line"] * h, n_frames=j["writer"].count,
            width=w, height=h, source_frames_read=i + 1,
            sample_time=("t = n/fps" if j["kind"] == "global" else "row r: t = n/fps + r*t_line"),
            row_time_quantum_s=(1 / float(f_hs) if j["kind"] == "rolling" else 0.0),  # rows snap to source frames
            gt_reference=args.gt_ref, gt_quality=args.gt_quality,
            gt_rule="any source GT frequency f appears at |f - fps*round(f/fps)|",
            source_gt_band_hz=args.gt_band,
            f_hz=list(args.gt_hz),
            f_alias_hz=[round(alias(f, float(j["fps"])), 3) for f in args.gt_hz],
        )
        (j["out"] / f"{j['stem']}.json").write_text(json.dumps(meta, indent=2))
        print("wrote", j["out"] / j["stem"], j["writer"].count, "frames", flush=True)


def _chain(first, rest):
    yield first
    yield from rest


def _selftest():
    """A 1-row-per-frame ramp source: rolling output row r must equal source frame n*k + offset[r]."""
    import tempfile
    h, w, n_src, f_hs, k = 40, 8, 400, 2000.0, 20
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "ramp.avi"
        wr = Writer(src, Fraction(int(f_hs)), w, h)
        for n in range(n_src):
            wr.write(np.full((h, w), n % 256, np.uint8))
        wr.close()
        ns = argparse.Namespace(src=str(src), fps=f_hs, out=tmp, name="t", decimate=[k], rolling=[k],
                                gt_ref="", gt_quality="test", gt_band="", gt_hz=[130.0])
        derive(ns)
        g = np.stack(list(frames_ffmpeg(Path(tmp) / f"t_global_fps{f_hs / k:g}.avi")))
        r = np.stack(list(frames_ffmpeg(Path(tmp) / f"t_rolling_fps{f_hs / k:g}.avi")))
        offsets, _ = rolling_rows(f_hs / k, f_hs, h)
        assert (g[:, 0, 0] == (np.arange(len(g)) * k) % 256).all(), "decimation timing wrong"
        expect = (np.arange(len(r))[:, None] * k + offsets[None, :]) % 256
        assert (r[:, :, 0] == expect).all(), "rolling row timing wrong"
        assert len(r) == math.floor((n_src - 1 - offsets.max()) / k) + 1
        meta = json.loads((Path(tmp) / f"t_global_fps{f_hs / k:g}.json").read_text())
        assert meta["f_alias_hz"] == [30.0], meta["f_alias_hz"]   # 130 Hz at 100 fps folds to 30
    print("derive selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?")
    ap.add_argument("--fps", type=float, help="true capture fps of the source")
    ap.add_argument("--out")
    ap.add_argument("--out-rolling", help="folder for --rolling outputs (default: --out)")
    ap.add_argument("--name")
    ap.add_argument("--decimate", type=int, nargs="*", default=[])
    ap.add_argument("--rolling", type=int, nargs="*", default=[])
    ap.add_argument("--gt-ref", default="")
    ap.add_argument("--gt-quality", default="measured")
    ap.add_argument("--gt-band", default="", help="known GT band of the source, e.g. '60-300 Hz sweep'")
    ap.add_argument("--gt-hz", type=float, nargs="*", default=[], help="known GT frequencies of the source")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        derive(a)
