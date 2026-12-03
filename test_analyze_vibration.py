"""Check: analyze_vibration reports the vibration frequency, not 2x it (run: .venv/bin/python test_analyze_vibration.py)."""
import tempfile
from pathlib import Path

import cv2
import numpy as np

from magnify import analyze_vibration

FPS, SECONDS, AMP_PX = 30.0, 6.0, 1.5
SIZE = (160, 120)  # w, h


def make_video(path, freq_hz, direction=(1.0, 0.0)):
    """Random texture translated by AMP_PX*sin(2*pi*f*t) along `direction`."""
    rng = np.random.default_rng(0)
    texture = cv2.GaussianBlur((rng.random((SIZE[1] + 40, SIZE[0] + 40)) * 255).astype(np.uint8), (5, 5), 1.5)
    dx, dy = np.asarray(direction) / np.hypot(*direction)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    for n in range(int(FPS * SECONDS)):
        s = AMP_PX * np.sin(2 * np.pi * freq_hz * n / FPS)
        m = np.float32([[1, 0, 20 + s * dx], [0, 1, 20 + s * dy]])
        frame = cv2.warpAffine(texture, m, (SIZE[0] + 40, SIZE[1] + 40))[40:40 + SIZE[1], 40:40 + SIZE[0]]
        out.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    out.release()


def check(freq_hz, direction, method):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v.avi"
        make_video(path, freq_hz, direction)
        got = analyze_vibration(str(path), (20, 20, 120, 80), FPS, method=method)["dominant_hz"]
    bin_hz = FPS / (FPS * SECONDS - 1)
    assert abs(got - freq_hz) <= 1.5 * bin_hz, f"{method} {direction}: expected {freq_hz} Hz, got {got:.3f} Hz"
    print(f"ok  {method:12s} dir={direction}  {freq_hz} Hz -> {got:.3f} Hz")


if __name__ == "__main__":
    for method in ("farneback", "lucas_kanade"):
        check(3.0, (1, 0), method)     # horizontal
        check(4.0, (0, 1), method)     # vertical
        check(2.5, (1, 1), method)     # diagonal
    print("all checks passed")
