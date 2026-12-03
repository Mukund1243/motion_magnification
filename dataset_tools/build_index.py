"""Write index.csv + README.md for the motion magnification benchmark.

One row per video. Synthetic and derived clips take their ground truth from the JSON next to them;
downloaded real clips take it from SOURCES below (keyed by folder name).
  --measure : also run the signed-flow FFT (synth.signed_flow_peak) and the app's analyze_vibration
              on every clip that has an ROI (synthetic), and store both detected frequencies.
Run: python build_index.py "/Volumes/Expansion/motion magnification" [--measure]
"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

VIDEO_EXT = {".avi", ".mp4", ".mov", ".mkv", ".cine", ".mraw"}
COLUMNS = ["path", "source", "license", "header_fps", "true_fps", "width", "height", "frames", "shutter",
           "regime", "tier", "gt_type", "gt_quality", "gt_path", "f_gt_hz", "f_alias_hz",
           "detected_signed_hz", "detected_app_hz", "notes"]

MIT = "MIT research use, patent pending"
SOURCES = {  # folder -> fixed metadata for downloaded clips
    "visualmic": dict(license=MIT, shutter="global", tier="hard", gt_type="played audio (-input.wav)",
                      gt_quality="measured", notes="Davis 2014 Visual Microphone; object motion is sound-filtered"),
    "visualmic_kitkat": dict(license=MIT, shutter="rolling", tier="hard", true_fps=60,
                             gt_type="played audio (-input.wav)", gt_quality="measured",
                             notes="Pentax K-01 DSLR rolling shutter; row readout time not published"),
    "vibrometry_rods": dict(license="MIT research", shutter="global", tier="medium", true_fps=2500,
                            gt_type="rod_properties.xlsx -> beam-theory modes", gt_quality="derived",
                            gt_path="rod_properties.xlsx",
                            notes="Davis 2015; loudspeaker ramp excitation; f_gt = cantilever modes 1-5 from beam theory "
                                  "(+-5% from diameter tolerance; real clamping lowers them, mode ratios are more reliable)"),
    "printer_bed": dict(license="CC BY 4.0", shutter="global", tier="hard", true_fps=1000,
                        gt_type="impedance-head force + acceleration, 25.6 kHz, hw-triggered",
                        gt_quality="measured", gt_path="measured_signals/", f_gt_hz="104;116;192",
                        notes="Photron SA-Z; 60-300 Hz sweep; sensor modes ~104/116/192 Hz (video sees 104/113); "
                              "full-frame motion ~0.003 px/frame"),
    "camelot": dict(license="CC BY 4.0", shutter="rolling", tier="medium",
                    gt_type="sensor signals (Excel, 200 Hz) per test", gt_quality="measured", true_fps=25,
                    gt_path="FOLDERS/*/A_signals/", f_gt_hz="3.1;7.8;13.7;30.5",
                    notes="Canon EOS 1100D (rolling CMOS); hammer impacts; bare-frame modes from Impulsive_Y sensors "
                          "(added masses shift them, e.g. 3.9/11.9/23.5 Hz); 13.7 and 30.5 Hz alias at 25 fps; "
                          "full-frame flow sees only <2 Hz drift, use an ROI on the frame"),
    "pines_manitou": dict(license="CC BY 4.0", shutter="rolling", tier="easy", gt_type="accelerometer + sway csv",
                          gt_quality="measured", source="tree_sway", notes="GoPro HERO4 (rolling CMOS)"),
    "oak_trout_lake": dict(license="CC BY 4.0", shutter="rolling", tier="easy", gt_type="accelerometer + sway csv",
                           gt_quality="measured", source="tree_sway", notes="consumer camcorder, iCatch SoC (rolling CMOS)"),
    "fir_niwot": dict(license="CC BY 4.0", shutter="rolling", tier="easy", gt_type="sway csv", gt_quality="measured",
                      source="tree_sway", notes="iPhone (rolling CMOS)"),
    "lado_roige_shaker": dict(license="CC BY 4.0", shutter="global", tier="medium", true_fps=800,
                              gt_type="known shaker sine frequency (in filename)", gt_quality="known excitation",
                              notes="files are already-magnified outputs (STB-VMM x20); header says 25 fps, true 800 "
                                    "(measured: 20/50 Hz peaks at 0.0250/0.0625 cyc/frame); 70 Hz clip is dominated "
                                    "by a ~28.7 Hz rig component, 70 Hz is the 3rd peak"),
    "dmd_structures": dict(license="CC BY 4.0", shutter="global", tier="medium", gt_type="mode-shape videos only",
                           gt_quality="none"),
}
# clamped-free Euler-Bernoulli modes 1-5: 22 in long, 1/8 in diameter, E and density from rod_properties.xlsx
ROD_HZ = {"steel": [7.21, 45.21, 126.6, 248.08, 410.11], "aluminum": [7.19, 45.08, 126.23, 247.35, 408.9],
          "copper": [5.13, 32.15, 90.02, 176.39, 291.59], "brass": [4.78, 29.97, 83.92, 164.45, 271.85]}
MIDI_HZ = [164.9, 195.9, 261.8, 293.8, 330.3, 391.8]   # note peaks of the Mary_MIDI input.wav (E3 G3 C4 D4 E4 G4)
DEMO_TRUE_FPS = {"guitar": 600, "camera": 300, "eye": 500, "throat": 1900, "car_engine": 400, "crane": 24}


def ffprobe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_read_packets", "-of", "json", str(path)],
                         capture_output=True, text=True)
    try:
        s = json.loads(out.stdout)["streams"][0]
    except (json.JSONDecodeError, KeyError, IndexError):
        return {}
    num, den = (int(v) for v in s.get("r_frame_rate", "0/1").split("/"))
    return dict(width=s.get("width"), height=s.get("height"), frames=s.get("nb_read_packets"),
                header_fps=round(num / den, 4) if den else "")


def regime_of(path):
    parts = path.parts
    for word in ("below_nyquist", "above_nyquist", "below", "above"):
        if word in parts:
            return word.replace("_nyquist", "")
    return ""


def row_from_json(path, meta, root):
    is_synth = "tier" in meta
    return dict(
        source="synthetic" if is_synth else path.parent.name,
        license="CC BY 4.0 (generated)" if is_synth else SOURCES.get(path.parent.name, {}).get("license", ""),
        true_fps=meta["fps"], shutter=meta["shutter"], regime=regime_of(path.relative_to(root)),
        tier=meta.get("tier", "hard"),
        gt_type=("exact synthetic sinusoid" if is_synth
                 else f"from {meta.get('derived_from', '')} at x{meta.get('decimation_factor')}; {meta.get('gt_rule', '')}"),
        gt_quality=meta.get("gt_quality", ""), gt_path=path.with_suffix(".json").name,
        f_gt_hz=";".join(map(str, meta.get("f_hz", []))) or meta.get("source_gt_band_hz", ""),
        f_alias_hz=";".join(map(str, meta.get("f_alias_hz", []))),
        notes=" ".join(filter(None, [
            f"t_line={meta['t_line_s']:.2e}s readout={meta['readout_s'] * 1e3:.2f}ms" if meta.get("t_line_s") else "",
            f"row times snap to {meta['row_time_quantum_s'] * 1e3:.1f}ms" if meta.get("row_time_quantum_s") else "",
            f"GT: {meta['gt_reference']}" if meta.get("gt_reference") else ""])),
    )


def tree_sway_hz(video):
    """Accelerometer 30-min sway frequency for this clip from the *_sway*.csv next to it ('trout-a' -> 'Trout-A*')."""
    hz = []
    for f in sorted(f for f in video.parent.glob("*sway*.csv") if not f.name.startswith("._")):
        rows = list(csv.DictReader(line.replace(", ", ",") for line in f.read_text().splitlines()))
        hz += [r["acc_30min_hz"] for r in rows if r["name"].lower().startswith(video.stem.lower())]
    return ";".join(hz)


def row_from_source(path, root):
    rel = path.relative_to(root)
    key = next((d for d in reversed(rel.parts[:-1]) if d in SOURCES), path.parent.name)   # .mraw sits in view_N/
    info = {"source": key, **SOURCES[key]} if key in SOURCES else {}   # SOURCES may group folders (tree_sway)
    if path.suffix.lower() == ".mraw":
        info["notes"] = "Photron raw (read with pyMRAW + .cih); lossless .avi copies sit in the source folder"
    if rel.parts[0] == "demo_no_gt":
        stem = path.stem.lower()
        fps = next((v for k, v in DEMO_TRUE_FPS.items() if k in stem), "")
        m = re.search(r"sr(\d+)", stem)
        info = dict(license=MIT, tier="demo", gt_type="filter band only", gt_quality="none",
                    true_fps=int(m.group(1)) if m and int(m.group(1)) > 1 else fps, source=rel.parts[1],
                    notes="header fps may be wrong; use true_fps")
    if path.parent.name == "visualmic":
        info["true_fps"] = 20000 if "20000Hz" in path.name else 2200
        info["gt_path"] = path.name.replace(".avi", ".wav")
    if path.parent.name == "visualmic_kitkat":
        info["gt_path"] = path.name.replace(".avi", ".wav")
    if path.parent.name in ("visualmic", "visualmic_kitkat") and "Mary_MIDI" in path.name:
        info["f_gt_hz"] = ";".join(map(str, MIDI_HZ))
    if path.parent.name == "vibrometry_rods":
        info["f_gt_hz"] = ";".join(map(str, ROD_HZ.get(path.name.split("_")[0], [])))
    if info.get("source") == "tree_sway":
        info["f_gt_hz"] = tree_sway_hz(path)
        info["gt_path"] = ";".join(sorted(f.name for f in path.parent.glob("*sway*.csv") if not f.name.startswith("._")))
    if path.parent.name == "lado_roige_shaker":
        m = re.search(r"(\d+)hz", path.name.lower())
        info["f_gt_hz"] = m.group(1) if m else ""
    info.setdefault("source", path.parent.name)
    info.setdefault("shutter", rel.parts[1].split("_")[0] if rel.parts[0] == "real" else "")
    info["regime"] = regime_of(rel)
    return info


def measure(path, meta, row):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from synth import signed_flow_peak
    from magnify import analyze_vibration
    roi = tuple(meta["roi_x_y_w_h"])
    row["detected_signed_hz"] = round(signed_flow_peak(path, roi, meta["fps"])[0], 3)
    row["detected_app_hz"] = round(analyze_vibration(str(path), roi, meta["fps"])["dominant_hz"], 3)


def build(root, do_measure):
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT and not p.name.startswith(".")):
        if "_logs" in path.parts:
            continue
        side = path.with_suffix(".json")
        if path.name.endswith("_h264.mp4"):
            side = path.with_name(path.name.replace("_h264.mp4", ".json"))
        meta = json.loads(side.read_text()) if side.exists() else None
        row = row_from_json(path, meta, root) if meta else row_from_source(path, root)
        row.update({k: v for k, v in ffprobe(path).items() if v not in (None, "")})
        row["path"] = str(path.relative_to(root))
        if do_measure and meta and "roi_x_y_w_h" in meta:
            measure(path, meta, row)
        rows.append(row)
        print(row["path"], flush=True)
    with open(root / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1])
    build(root, "--measure" in sys.argv[2:])
