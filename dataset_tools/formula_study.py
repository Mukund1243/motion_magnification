"""Aliasing-recovery formulas evaluated on benchmark_results/results.csv.

For every GT frequency f_true above Nyquist, take the detected peak closest to its alias and recover f_true with:
  A  as written:     k = round(f_true/fps);  F = k*fps + f_alias
  B  signed fold:    F = k*fps + s*f_alias,  s = +1 if f_true >= k*fps else -1
  C  prior band:     candidates {m*fps +- f_alias} inside [f0(1-w), f0(1+w)]; correct only if exactly one candidate
                     and it is right (w = 10/20/50 %, f0 = a rough prior of the frequency; here f0 = f_true)
  D  multi-rate:     same source at 2-3 frame rates; keep frequencies whose folds agree with a detection at every rate
Detection inputs: app peak (what the graph shows), app peak / 2, signed-flow peak (top-3 for picking the closest).
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

TOL_REL, TOL_BINS = 0.03, 2
PRIOR_WIDTHS = (0.10, 0.20, 0.50)
F_MAX = 500.0  # physical prior for multi-rate search (Hz)


def fold(f, fps):
    return abs(f - fps * round(f / fps))


def nums(text):
    return [float(v) for v in str(text).split(";") if v.strip()] if text not in ("", None) else []


def ok(f, f_true, df):
    return abs(f - f_true) <= max(TOL_REL * f_true, TOL_BINS * df)


def detections(row, method):
    if method == "oracle":  # perfect detection: the exact expected aliases (isolates formula error from detection error)
        fps = float(row["fps"])
        return [fold(f, fps) for f in nums(row["f_gt_hz"])]
    if method == "app":
        return nums(row["mag_app_peak_hz"])
    if method == "app_halved":
        return nums(row["mag_app_halved_hz"])
    return nums(row["mag_signed_top3_hz"])


def recover_rows(rows):
    out = []
    for r in rows:
        if r.get("error") or not r.get("fps"):
            continue
        fps, df = float(r["fps"]), float(r["df_hz"])
        for f_true in nums(r["f_gt_hz"]):
            if f_true <= fps / 2:
                continue
            alias = fold(f_true, fps)
            if alias < 3 * df:
                continue  # folds onto DC; not scoreable
            k = round(f_true / fps)
            s = 1 if f_true >= k * fps else -1
            for method in ("oracle", "app", "app_halved", "signed"):
                dets = detections(r, method)
                if not dets:
                    continue
                d = min(dets, key=lambda v: abs(v - alias))
                row = dict(path=r["path"], source=r["source"], shutter=r["shutter"], tier=r["tier"], fps=fps,
                           f_true=f_true, expected_alias=round(alias, 3), method=method, f_alias_detected=d,
                           alias_detected_ok=ok(d, alias, df), k=k, true_side="+" if s > 0 else "-")
                fa, fb = k * fps + d, k * fps + s * d
                row.update(A_F=round(fa, 3), A_err_hz=round(fa - f_true, 3), A_ok=ok(fa, f_true, df),
                           B_F=round(fb, 3), B_err_hz=round(fb - f_true, 3), B_ok=ok(fb, f_true, df))
                for w in PRIOR_WIDTHS:
                    lo, hi = f_true * (1 - w), f_true * (1 + w)
                    cands = sorted({m * fps + sg * d for m in range(int(hi / fps) + 2) for sg in (1, -1)
                                    if lo <= m * fps + sg * d <= hi})
                    tag = f"C{int(w * 100)}"
                    row[f"{tag}_n_candidates"] = len(cands)
                    row[f"{tag}_candidates"] = ";".join(f"{c:.2f}" for c in cands)
                    row[f"{tag}_ok"] = len(cands) == 1 and ok(cands[0], f_true, df)
                out.append(row)
    return out


def group_key(path):
    return re.sub(r"_fps[\d.]+\.avi$", "", path.split("/")[-1])


def multirate_rows(rows):
    groups = defaultdict(list)
    for r in rows:
        if r.get("error") or not r.get("fps") or not r["path"].startswith("real"):
            continue
        if re.search(r"_fps[\d.]+\.avi$", r["path"]) and r["regime"] == "above":
            groups[(r["shutter"], group_key(r["path"]))].append(r)
    out = []
    for (shutter, name), members in sorted(groups.items()):
        if len(members) < 2:
            continue
        for method in ("oracle", "app", "app_halved", "signed"):
            rates = [(float(m["fps"]), float(m["df_hz"]), detections(m, method)) for m in members]
            tol_df = max(df for _, df, _ in rates)
            # candidates from the lowest-ambiguity view: unfold every detection at the highest fps
            fps0, _, d0 = max(rates)
            cands = sorted({m * fps0 + sg * d for d in d0 for m in range(int(F_MAX / fps0) + 2)
                            for sg in (1, -1) if 0 < m * fps0 + sg * d <= F_MAX})
            consensus = []
            for f in cands:
                tol = max(0.01 * f, TOL_BINS * tol_df)
                if all(any(abs(fold(f, fps) - d) <= tol for d in dets) for fps, _, dets in rates):
                    if not consensus or f - consensus[-1] > tol:
                        consensus.append(f)
            gts = nums(members[0]["f_gt_hz"])
            hit = [g for g in gts if any(ok(c, g, tol_df) for c in consensus)]
            above = [g for g in gts if g > min(fps for fps, _, _ in rates) / 2]
            out.append(dict(shutter=shutter, group=name, fps_set=";".join(str(fps) for fps, _, _ in sorted(rates)),
                            method=method, f_gt=";".join(map(str, gts)), n_consensus=len(consensus),
                            consensus_hz=";".join(f"{c:.2f}" for c in consensus[:25]),
                            gt_recovered=";".join(map(str, hit)), n_gt_recovered=len(hit),
                            n_gt_above_min_nyq=len(above),
                            precision=round(len([c for c in consensus if any(ok(c, g, tol_df) for g in gts)])
                                            / len(consensus), 3) if consensus else ""))
    return out


def write(rows, path):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def study(out_dir: Path):
    rows = list(csv.DictReader(open(out_dir / "results.csv")))
    rec = recover_rows(rows)
    write(rec, out_dir / "formula_results.csv")
    mr = multirate_rows(rows)
    write(mr, out_dir / "multirate_results.csv")
    print(f"{len(rec)} formula rows, {len(mr)} multi-rate rows")


if __name__ == "__main__":
    # self-check: 192 Hz at 125 fps -> alias 58; A gives 308, B gives 192
    r = dict(path="x", source="s", shutter="global", tier="t", fps="125", df_hz="0.5", f_gt_hz="192",
             mag_app_peak_hz="58", mag_app_halved_hz="29", mag_signed_top3_hz="58;10;3", error="")
    got = {x["method"]: x for x in recover_rows([r])}["signed"]
    assert got["A_F"] == 308 and not got["A_ok"] and got["B_F"] == 192 and got["B_ok"], got
    print("formula_study self-check OK")
