#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# pool_windows_delta_generic_final.py
#
# Purpose
# - Build window-level samples from frame-level features merged with ATE (no-align) or RPE.
# - Label is ΔATE over the window: y = ate_end - ate_start.
# - Compatible with attach_timeseries_ate_to_frames_final.py output (requires bag_path, t, ate).
#
import argparse, numpy as np, pandas as pd
from pathlib import Path

BASE_EXCLUDE = {
    'bag_path','env','speed','frame_idx','t',
    'ate','error','t_start','t_end','n_frames','y'
}

def build_feature_columns(df: pd.DataFrame):
    # numeric columns only, excluding identifiers/labels and RPE (GT-dependent) channels
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    exclude = set(BASE_EXCLUDE)
    exclude.update([c for c in df.columns if c.startswith('rpe_')])
    return [c for c in num_cols if c not in exclude]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, help="scan_features_with_ate.csv (must include 'bag_path','t','ate')")
    ap.add_argument('--win', type=float, default=60.0, help='window size [sec]')
    ap.add_argument('--step', type=float, default=20.0, help='step size [sec]')
    ap.add_argument('--min-frames', type=int, default=10, help='min frames per window to keep')
    ap.add_argument('--right-open', action='store_true', help='use [t>=start, t<end) instead of [t>=start, t<=end]')
    ap.add_argument('--out', required=True)
    args=ap.parse_args()

    df = pd.read_csv(args.csv)
    for c in ('bag_path','t','ate'):
        if c not in df.columns:
            raise ValueError(f"missing column '{c}' in {args.csv}")

    df = df.sort_values(['bag_path','t']).reset_index(drop=True)
    feat_cols = build_feature_columns(df)
    if not feat_cols:
        raise ValueError('No usable feature columns after excluding leakage/ids.')

    rows = []
    for bag, g in df.groupby('bag_path', sort=False):
        tmin, tmax = float(g['t'].min()), float(g['t'].max())
        s = tmin
        while s + args.win <= tmax + 1e-9:
            e = s + args.win
            if args.right_open:
                w = g[(g['t'] >= s) & (g['t'] < e)]
            else:
                w = g[(g['t'] >= s) & (g['t'] <= e)]
            if len(w) >= args.min_frames:
                ate_s = w['ate'].iloc[0]
                ate_e = w['ate'].iloc[-1]
                if np.isfinite(ate_s) and np.isfinite(ate_e):
                    rec = {
                        'bag_path': bag,
                        'env': w['env'].iloc[0] if 'env' in w.columns else None,
                        'speed': w['speed'].iloc[0] if 'speed' in w.columns else None,
                        't_start': float(s),
                        't_end': float(e),
                        'n_frames': int(len(w)),
                        'y': float(ate_e - ate_s),
                    }
                    ww = w[feat_cols]
                    # aggregate stats
                    for c in feat_cols:
                        v = ww[c]
                        rec[f'{c}_mean'] = float(v.mean())
                        rec[f'{c}_std']  = float(v.std(ddof=0))
                        rec[f'{c}_med']  = float(v.median())
                        rec[f'{c}_iqr']  = float(v.quantile(0.75) - v.quantile(0.25))
                    rows.append(rec)
            s += args.step

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print('[!] No windows produced. Adjust --min-frames / --win / --step.')
        pd.DataFrame(columns=['bag_path','t_start','t_end','n_frames','y']).to_csv(out, index=False)
        return

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out, index=False)
    print(f"[✓] Saved {out} rows={len(out_df)} cols={len(out_df.columns)}")
    print(f"[INFO] Features aggregated: {len(feat_cols)} (examples: {feat_cols[:8]})")

if __name__ == '__main__':
    main()
