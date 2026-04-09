#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# attach_timeseries_ate_to_frames_final.py
#
# Purpose
# - Merge LaserScan frame features with frame-wise ATE/RPE computed on the LaserScan timeline.
# - Compatible with outputs from `compute_ate_on_laserscan_timeline_final.py` (no-align ATE; columns: bag_path,t,error).
# - Robust to path differences (absolute vs relative) by joining on the last TWO path components (env/run).
# - Preserves original row order from frames CSV and appends 'ate' (or 'rpe_*') columns.
#
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def to_posix(s: pd.Series) -> pd.Series:
    return s.apply(lambda x: Path(str(x)).as_posix())

def bag_key(s: pd.Series) -> pd.Series:
    def _k(p):
        parts = Path(str(p)).as_posix().split('/')
        if len(parts) >= 2:
            return '/'.join(parts[-2:])
        return parts[-1]
    return s.apply(_k)

def nearest_match(group_t: np.ndarray, ref_t: np.ndarray, ref_v: np.ndarray,
                  tol: float, exact: bool) -> np.ndarray:
    if ref_t.size == 0:
        return np.full(group_t.shape, np.nan, dtype=float)
    order = np.argsort(ref_t)
    ref_t = ref_t[order]
    ref_v = ref_v[order]
    idx = np.searchsorted(ref_t, group_t, side='left')
    idx_left = np.clip(idx - 1, 0, ref_t.size - 1)
    idx_right = np.clip(idx,     0, ref_t.size - 1)
    left_diff  = np.abs(group_t - ref_t[idx_left])
    right_diff = np.abs(group_t - ref_t[idx_right])
    choose_right = right_diff < left_diff
    best_idx  = np.where(choose_right, idx_right, idx_left)
    best_diff = np.where(choose_right, right_diff, left_diff)
    if exact:
        ok = best_diff == 0.0
    else:
        ok = best_diff <= tol
    out = np.full(group_t.shape, np.nan, dtype=float)
    out[ok] = ref_v[best_idx][ok]
    return out

def maybe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors='coerce')

def force_relative_per_bag(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key, g in df.groupby('_bag_key', sort=False):
        gg = g.copy()
        shift = float(gg['t'].min())
        gg['t'] = gg['t'] - shift
        out.append(gg)
    return pd.concat(out, ignore_index=True) if out else df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="Feature CSV with columns: bag_path, t, ...")
    ap.add_argument("--ts_ate", required=True, help="ATE/RPE CSV with columns: bag_path, t, (error|ate|rpe_trans|rpe_yaw)")
    ap.add_argument("--out", required=True, help="Output merged CSV path")
    ap.add_argument("--tolerance", type=float, default=0.30, help="Max |Δt| (sec) for nearest match")
    ap.add_argument("--auto-offset", action="store_true",
                    help="Shift ts_ate times per-bag by (frames.t.min - ts_ate.t.min)")
    ap.add_argument("--force-relative", action="store_true",
                    help="Make BOTH frames.t and ts_ate.t per-bag relative (t := t - t_min). Overrides --auto-offset.")
    ap.add_argument("--exact", action="store_true",
                    help="Require exact timestamp equality (disables tolerance)")
    ap.add_argument("--print-stats", action="store_true",
                    help="Print per-bag min/max t for frames and ts_ate for debugging")
    args = ap.parse_args()

    df = pd.read_csv(args.frames)
    ts = pd.read_csv(args.ts_ate)

    # Schema checks
    for c in ("bag_path", "t"):
        if c not in df.columns:
            raise ValueError(f"frames missing required column: {c}")
    for c in ("bag_path", "t"):
        if c not in ts.columns:
            raise ValueError(f"ts_ate missing required column: {c}")

    # Normalize paths + derive key
    df["_bag_path_posix"] = to_posix(df["bag_path"]).astype(str)
    ts["_bag_path_posix"] = to_posix(ts["bag_path"]).astype(str)
    df["_bag_key"] = bag_key(df["_bag_path_posix"])
    ts["_bag_key"] = bag_key(ts["_bag_path_posix"])

    # Accept 'error' or 'ate'; also allow RPE columns
    ts = ts.copy()
    if "ate" not in ts.columns and "error" in ts.columns:
        ts["ate"] = ts["error"]
    if not (("ate" in ts.columns) or ("rpe_trans" in ts.columns) or ("rpe_yaw" in ts.columns)):
        raise ValueError("ts_ate must contain one of: 'ate', 'error', 'rpe_trans'/'rpe_yaw'")

    # Ensure numeric time
    df["t"] = maybe_numeric(df["t"])
    ts["t"] = maybe_numeric(ts["t"])

    # Optional time normalization
    if args.force_relative:
        df = force_relative_per_bag(df)
        ts = force_relative_per_bag(ts)
    elif args.auto_offset:
        adj = []
        for key, h in ts.groupby("_bag_key", sort=False):
            g = df[df["_bag_key"] == key]
            if g.empty:
                adj.append(h); continue
            offset = float(g["t"].min() - h["t"].min())
            hh = h.copy()
            hh["t"] = hh["t"] + offset
            adj.append(hh)
        ts = pd.concat(adj, ignore_index=True)

    # Optional diagnostics
    if args.print-stats:
        def stats(x):
            return dict(n=len(x), t_min=float(np.nanmin(x["t"])) if len(x) else np.nan,
                              t_max=float(np.nanmax(x["t"])) if len(x) else np.nan)
        s_frames = df.groupby("_bag_key").apply(stats).to_list()
        s_ts     = ts.groupby("_bag_key").apply(stats).to_list()
        print("[STATS] frames per-key (first 5):", s_frames[:5])
        print("[STATS] ts_ate per-key (first 5):", s_ts[:5])

    # Prepare outputs
    ate_out = np.full(len(df), np.nan, dtype=float) if "ate" in ts.columns else None
    rpe_trans_out = np.full(len(df), np.nan, dtype=float) if "rpe_trans" in ts.columns else None
    rpe_yaw_out   = np.full(len(df), np.nan, dtype=float) if "rpe_yaw" in ts.columns else None

    ts_groups = {k: g for k, g in ts.groupby("_bag_key", sort=False)}

    for key, g in df.groupby("_bag_key", sort=False):
        h = ts_groups.get(key)
        if h is None or h.empty:
            continue
        gt = g["t"].to_numpy(dtype=float)
        rt = h["t"].to_numpy(dtype=float)

        if ate_out is not None:
            rv = h["ate"].to_numpy(dtype=float)
            vals = nearest_match(gt, rt, rv, tol=args.tolerance, exact=args.exact)
            ate_out[g.index.to_numpy()] = vals

        if rpe_trans_out is not None:
            rv = h["rpe_trans"].to_numpy(dtype=float)
            vals = nearest_match(gt, rt, rv, tol=args.tolerance, exact=args.exact)
            rpe_trans_out[g.index.to_numpy()] = vals

        if rpe_yaw_out is not None:
            rv = h["rpe_yaw"].to_numpy(dtype=float)
            vals = nearest_match(gt, rt, rv, tol=args.tolerance, exact=args.exact)
            rpe_yaw_out[g.index.to_numpy()] = vals

    df_out = df.copy()
    if ate_out is not None:
        df_out["ate"] = ate_out
    if rpe_trans_out is not None:
        df_out["rpe_trans"] = rpe_trans_out
    if rpe_yaw_out is not None:
        df_out["rpe_yaw"] = rpe_yaw_out

    # Drop helper cols
    df_out.drop(columns=[c for c in df_out.columns if c.startswith("_bag_")],
                inplace=True, errors="ignore")

    # Print summary
    if ate_out is not None:
        cov = float(np.isfinite(ate_out).sum()) / len(df_out) * 100 if len(df_out) else 0.0
        print(f"[INFO] frames={len(df_out)}, matched_ate={int(np.isfinite(ate_out).sum())} ({cov:.1f}%), tol={args.tolerance}s, exact={args.exact}, auto_offset={args.auto_offset}, force_relative={args.force_relative}")
    else:
        print(f"[INFO] frames={len(df_out)}, RPE-only merge, tol={args.tolerance}s")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(Path(args.out), index=False)
    print(f"[✓] Saved {args.out} rows={len(df_out)}")

if __name__ == "__main__":
    main()
