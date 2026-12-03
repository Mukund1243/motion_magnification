"""Merge re-runs into benchmark_results/results.csv, add a lighting-flicker check, run the formula study, print tables.

  python dataset_tools/summarize.py
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "benchmark_results"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from formula_study import fold, study  # noqa: E402

FLICKER_HZ = (100.0, 120.0, 200.0, 240.0)  # 2x and 4x the 50/60 Hz mains: lamp flicker
METHODS = ("app", "app_halved", "signed")  # result columns; formula study also has "oracle"


def merge():
    main = OUT / "_runs" / "results_main.csv"
    if not main.exists():
        main.parent.mkdir(exist_ok=True)
        shutil.copy(OUT / "results.csv", main)
    d = pd.read_csv(main)
    for sub in ("visualmic_trimmed", "rerun"):
        p = OUT / sub / "results.csv"
        if p.exists():
            r = pd.read_csv(p)
            r = r[r.error.isna()]
            d = pd.concat([d[~d.path.isin(r.path)], r], ignore_index=True)
    return d.sort_values("path").reset_index(drop=True)


def flicker_flags(d):
    def is_flicker(row, col):
        v = row[col]
        if pd.isna(v) or pd.isna(row["fps"]):
            return False
        tol = max(0.03 * v, 2 * row["df_hz"])
        aliases = [fold(f, row["fps"]) for f in FLICKER_HZ]
        # aliases that fold onto ~DC (e.g. 100 Hz at 25 fps) are indistinguishable from drift: not counted
        return any(abs(v - a) <= tol for a in aliases if a >= 3 * row["df_hz"])
    for m in ("app", "signed"):
        d[f"mag_{m}_is_flicker"] = d.apply(lambda r: is_flicker(r, f"mag_{m}_peak_hz"), axis=1)
    d["flicker_alias_hz"] = d.apply(
        lambda r: ";".join(f"{fold(f, r['fps']):.2f}" for f in FLICKER_HZ) if pd.notna(r["fps"]) else "", axis=1)
    return d


def pct(s):
    return f"{100 * s.mean():.0f}%"


def table(d, by):
    cols = {f"mag_{m}_match": f"{m} (magnified)" for m in METHODS}
    cols.update({"raw_signed_match": "signed (raw video)", "mag_signed_top3_match": "signed top-3 (magnified)"})
    g = d.groupby(by)
    t = g[list(cols)].mean().mul(100).round(0).astype(int).rename(columns=cols)
    t.insert(0, "clips", g.size())
    t["chance"] = g.chance_baseline.mean().mul(100).round(0).astype(int)
    return t.to_markdown()


def main():
    d = flicker_flags(merge())
    d.to_csv(OUT / "results.csv", index=False)
    study(OUT)
    ok = d[d.error.isna()].copy()
    ok["set"] = ok.path.str.split("/").str[0]
    print(f"clips {len(d)}, ok {len(ok)}, errors {d.error.notna().sum()}")
    print("\n## overall\n", table(ok.assign(all="all"), ["all"]))
    print("\n## set x shutter x regime\n", table(ok, ["set", "shutter", "regime"]))
    print("\n## synthetic tier\n", table(ok[ok.set == "synthetic"].assign(h264=ok.path.str.contains("h264")),
                                        ["tier", "h264"]))
    print("\n## real source\n", table(ok[ok.set == "real"], ["source", "shutter"]))
    real = ok[ok.set == "real"]
    print("\nreal: app peak in lowest 3 bins", pct(real.mag_app_peak_hz <= 3 * real.df_hz),
          "| app peak = flicker alias", pct(real.mag_app_is_flicker),
          "| signed peak = flicker alias", pct(real.mag_signed_is_flicker))
    print("synthetic: app consistent with 2f artifact", pct(ok[ok.set == "synthetic"].mag_app_match_2x_artifact),
          "| real:", pct(real.mag_app_match_2x_artifact))
    f = pd.read_csv(OUT / "formula_results.csv")
    print("\n## formula (rows = GT tone above Nyquist x detection method)")
    for m, g in f.groupby("method"):
        good = g[g.alias_detected_ok]
        line = {k: pct(good[f"{k}_ok"]) if len(good) else "-" for k in ("A", "B", "C10", "C20", "C50")}
        print(f"{m:11s} tones={len(g):3d} alias found={len(good):3d} ({pct(g.alias_detected_ok)}) | "
              f"given alias found: {line} | A on all: {pct(g.A_ok)} B on all: {pct(g.B_ok)}")
    print("side of fold for all above-Nyquist tones:", f.drop_duplicates(["path", "f_true"]).true_side.value_counts().to_dict())
    print("C candidates mean:", {w: round(f[f'C{w}_n_candidates'].mean(), 2) for w in (10, 20, 50)})
    mr = pd.read_csv(OUT / "multirate_results.csv")
    print("\n## multi-rate\n", mr[["shutter", "group", "fps_set", "method", "n_consensus", "gt_recovered",
                                    "precision"]].to_markdown(index=False))


if __name__ == "__main__":
    main()
