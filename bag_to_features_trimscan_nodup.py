#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bag_to_features_trimscan.py
- Read ROS2 bags, extract /scan features with head/tail trimming.
- Features per frame: stats, distribution shape, inter-frame diffs, symmetry.
- Saves per-bag CSV and a merged CSV.
"""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
from rosbags.highlevel import AnyReader
from rosbags.typesys import get_types_from_msg, register_types

LASERSCAN_ID = 'sensor_msgs/msg/LaserScan'
laserscan_msg = """
std_msgs/Header header
float32 angle_min
float32 angle_max
float32 angle_increment
float32 time_increment
float32 scan_time
float32 range_min
float32 range_max
float32[] ranges
float32[] intensities
"""
register_types(get_types_from_msg(laserscan_msg, LASERSCAN_ID))

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--topic", default="/scan")
    ap.add_argument("--trim-head-s", type=float, default=4.0)
    ap.add_argument("--trim-tail-s", type=float, default=4.0)
    ap.add_argument("--fixed-bins", type=int, default=360)
    ap.add_argument("--hist-bins", type=int, default=32)
    ap.add_argument("--diff-tau", type=float, default=0.05)
    ap.add_argument("--env-depth", type=int, default=2)
    ap.add_argument("--speed-key", default="speed_")
    return ap.parse_args()

def path_env_speed(bag_dir: Path, env_depth=2, speed_key="speed_"):
    parts = bag_dir.parts
    env = None
    if env_depth > 0 and len(parts) >= env_depth:
        env = "/".join(parts[-(env_depth+1):-1])
    speed = None
    for p in bag_dir.parents:
        name = p.name
        if speed_key in name:
            try:
                speed = float(name.split(speed_key,1)[1]); break
            except Exception:
                continue
    return env, speed

def entropy_from_hist(x, bins=32):
    if len(x) == 0: return np.nan
    hist, _ = np.histogram(x, bins=bins, density=True)
    p = hist / (np.sum(hist) + 1e-9); p = p[p > 0]
    return -np.sum(p * np.log(p + 1e-12))

def skew_kurt(x):
    if len(x) == 0: return (np.nan, np.nan)
    m = np.mean(x); s = np.std(x) + 1e-9; z = (x - m) / s
    return float(np.mean(z**3)), float(np.mean(z**4) - 3.0)

def rebin_by_angle(ranges, angle_min, angle_increment, n_bins):
    if len(ranges) == 0 or n_bins <= 0 or angle_increment == 0: return np.array([])
    angle_max = angle_min + angle_increment * (len(ranges)-1)
    src = np.linspace(angle_min, angle_max, len(ranges))
    dst = np.linspace(angle_min, angle_max, n_bins)
    y = np.asarray(ranges, dtype=float); mask = np.isfinite(y)
    if mask.sum() < 2: return np.full(n_bins, np.nan)
    return np.interp(dst, src[mask], y[mask], left=np.nan, right=np.nan)

def symmetry_features(vec):
    v = np.asarray(vec, dtype=float); n = len(v)
    if n < 4: return dict(sym_abs_mean=np.nan, sym_corr=np.nan)
    if n % 2 == 1: v = v[:-1]; n = len(v)
    left, right = v[:n//2], v[n//2:][::-1]
    mask = np.isfinite(left) & np.isfinite(right)
    if mask.sum() < 3: return dict(sym_abs_mean=np.nan, sym_corr=np.nan)
    d = np.abs(left[mask] - right[mask]); sym_abs_mean = float(np.mean(d))
    lz = left[mask] - left[mask].mean(); rz = right[mask] - right[mask].mean()
    denom = (np.sqrt((lz**2).sum()) * np.sqrt((rz**2).sum()) + 1e-9)
    sym_corr = float((lz*rz).sum() / denom)
    return dict(sym_abs_mean=sym_abs_mean, sym_corr=sym_corr)

def frame_features(vec, prev_vec=None, hist_bins=32, diff_tau=0.05):
    x = vec[np.isfinite(vec)]
    if x.size == 0:
        base = dict(count_valid=0, min=np.nan, max=np.nan, mean=np.nan, median=np.nan,
                    std=np.nan, q25=np.nan, q75=np.nan, iqr=np.nan, p10=np.nan, p90=np.nan,
                    entropy=np.nan, skew=np.nan, kurt=np.nan, mad=np.nan)
    else:
        q25, q75 = np.percentile(x, [25, 75]); p10, p90 = np.percentile(x, [10, 90])
        skew, kurt = skew_kurt(x); mad = float(np.median(np.abs(x - np.median(x))))
        base = dict(count_valid=int(x.size), min=float(np.min(x)), max=float(np.max(x)),
                    mean=float(np.mean(x)), median=float(np.median(x)), std=float(np.std(x)),
                    q25=float(q25), q75=float(q75), iqr=float(q75-q25), p10=float(p10), p90=float(p90),
                    entropy=float(entropy_from_hist(x, bins=hist_bins)), skew=float(skew), kurt=float(kurt), mad=mad)
    if prev_vec is None or len(prev_vec) != len(vec):
        diffs = dict(diff_l1=np.nan, diff_l2=np.nan, diff_mean_abs=np.nan, frac_changed=np.nan)
    else:
        a, b = vec, prev_vec; mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() == 0:
            diffs = dict(diff_l1=np.nan, diff_l2=np.nan, diff_mean_abs=np.nan, frac_changed=np.nan)
        else:
            d = np.abs(a[mask]-b[mask])
            diffs = dict(diff_l1=float(np.sum(d)), diff_l2=float(np.sqrt(np.sum(d*d))),
                         diff_mean_abs=float(np.mean(d)), frac_changed=float(np.mean(d > diff_tau)))
    base.update(diffs); base.update(symmetry_features(vec)); return base

def read_scan_series(bag_dir: Path, topic="/scan", fixed_bins=360):
    if not list(bag_dir.glob("*.db3")): return []
    out = []
    with AnyReader([bag_dir]) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns: return []
        conn = conns[0]
        for _, stamp, raw in reader.messages(connections=[conn]):
            msg = reader.deserialize(raw, conn.msgtype)
            ang_min = float(getattr(msg, 'angle_min', 0.0))
            ang_inc = float(getattr(msg, 'angle_increment', 0.0))
            ranges = np.array(getattr(msg, 'ranges', []), dtype=float)
            vec = rebin_by_angle(ranges, ang_min, ang_inc, fixed_bins)
            rmin = float(getattr(msg, 'range_min', 0.0)); rmax = float(getattr(msg, 'range_max', np.nan))
            if np.isfinite(rmax): vec = np.where(np.isfinite(vec), np.clip(vec, rmin, rmax), np.nan)
            out.append((stamp/1e9, vec))
    if not out: return []
    t0 = out[0][0]
    return [(t - t0, v) for (t, v) in out]

def main():
    a = parse_args()
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    bag_dirs = [Path(p).parent for p in glob.glob(f"{a.root}/**/*.db3", recursive=True)]
    if not bag_dirs:
        print("[!] No rosbag_0.db3 found under", a.root); return
    all_rows = []
    for bag_dir in sorted(bag_dirs):
        env, speed = path_env_speed(bag_dir, env_depth=a.env_depth, speed_key=a.speed_key)
        series = read_scan_series(bag_dir, topic=a.topic, fixed_bins=a.fixed_bins)
        if not series:
            print(f"[!] Skip (no {a.topic}) {bag_dir}"); continue
        times = np.array([t for t,_ in series])
        t_start, t_end = float(times[0] + a.trim_head_s), float(times[-1] - a.trim_tail_s)
        rows, prev_vec = [], None
        for idx, (t, vec) in enumerate(series):
            if t < t_start or t > t_end: continue
            feats = frame_features(vec, prev_vec, hist_bins=a.hist_bins, diff_tau=a.diff_tau)
            row = dict(bag_path=Path(bag_dir).resolve().as_posix(), env=env, speed=speed, frame_idx=idx, t=float(t))
            row.update(feats); rows.append(row); prev_vec = vec
        if not rows:
            print(f"[!] All frames trimmed for {bag_dir}"); continue
        df = pd.DataFrame(rows)
        # Build env-aware subdirectory to avoid overwriting same run names across speeds/environments
        if env:
            env_dir = outdir / Path(*env.split('/'))
        else:
            env_dir = outdir
        env_dir.mkdir(parents=True, exist_ok=True)
        out_csv = env_dir / f"{bag_dir.name}_scan_features.csv"
        df.to_csv(out_csv, index=False)
        print(f"[+] Saved {out_csv} ({len(df)} frames, t≈{df['t'].min():.2f}~{df['t'].max():.2f}s, env={env}, speed={speed})")
        all_rows.append(df)
    if all_rows:
        merged = pd.concat(all_rows, ignore_index=True); merged_csv = outdir / "scan_features_all.csv"
        merged.to_csv(merged_csv, index=False)
        print(f"[+] Saved merged CSV: {merged_csv} ({len(merged)} rows)")
    else:
        print("[!] No features produced.")

if __name__ == "__main__":
    main()
