#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# train_n_eval_final.py  (callbacks-safe, verbose-free, metric unified)
#
# Purpose
# - Train/evaluate tree models to predict ΔATE (y) from window-pooled features.
# - Leakage-safe feature selection (exclude labels/ids), group-wise CV by bag_path.
# - Saves CV metrics, OOF predictions, per-fold feature importances (if available),
#   and the exact feature list used.
#
# Extras
# - Per-fold prediction latency (ms/sample) measured on validation split.
# - Early stopping for LightGBM/XGBoost via *callbacks* for maximum version-compatibility.
#
import argparse, time, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from joblib import dump

# Optional libraries
HAVE_LGBM = True
HAVE_XGB  = True
try:
    from lightgbm import LGBMRegressor
    from lightgbm import early_stopping as lgb_early_stopping
    from lightgbm import log_evaluation as lgb_log_evaluation
except Exception:
    HAVE_LGBM = False
try:
    from xgboost import XGBRegressor
    try:
        # modern API
        from xgboost.callback import EarlyStopping as xgb_EarlyStopping
    except Exception:
        xgb_EarlyStopping = None
except Exception:
    HAVE_XGB = False

# Columns to exclude from features (labels/ids/metadata)
EXCLUDE = {'y','bag_path','env','speed','t_start','t_end','n_frames'}

def load_dataset(csv_path, target_col='y', drop_col_nan_pct=0.5, verbose=True):
    df = pd.read_csv(csv_path)
    if target_col not in df.columns:
        raise ValueError(f"target '{target_col}' not in CSV.")
    y = df[target_col].values
    mask = np.isfinite(y)
    df = df.loc[mask].reset_index(drop=True); y = y[mask]

    # Replace inf -> NaN; filter features
    df = df.replace([np.inf, -np.inf], np.nan)
    feat_cols = [c for c in df.columns if c not in EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]
    # Drop fully-NaN cols
    feat_cols = [c for c in feat_cols if not df[c].isna().all()]
    # Drop high-NaN cols
    nan_ratio = df[feat_cols].isna().mean()
    bad_cols = nan_ratio[nan_ratio > drop_col_nan_pct].index.tolist()
    feat_cols = [c for c in feat_cols if c not in bad_cols]

    if verbose:
        print(f"[INFO] rows={len(df)} usable_feats={len(feat_cols)} (dropped_highNaN={len(bad_cols)})")
        if bad_cols:
            print(f"[INFO] dropped cols (NaN>{drop_col_nan_pct:.0%}): {bad_cols[:10]}{' ...' if len(bad_cols)>10 else ''}")
    if len(feat_cols) == 0:
        raise ValueError("No usable feature columns after NaN filtering.")
    return df, feat_cols, y

def save_importance(model, feat_cols, out_csv: Path):
    imp = None
    if hasattr(model, 'feature_importances_'):
        imp = np.asarray(model.feature_importances_, float)
    elif hasattr(model, 'booster_') and hasattr(model.booster_, 'feature_importance'):  # some lgbm forms
        imp = np.asarray(model.booster_.feature_importance(), float)
    if imp is None:
        return
    pd.DataFrame({"feature": feat_cols, "importance": imp}).sort_values("importance", ascending=False)\
      .to_csv(out_csv, index=False)

def build_models():
    models = {
        'DecisionTree': Pipeline([('impute', SimpleImputer(strategy='median')),
                                  ('model', DecisionTreeRegressor(
                                      max_depth=6, min_samples_leaf=8,
                                      random_state=42))]),
        'RandomForest': Pipeline([('impute', SimpleImputer(strategy='median')),
                                  ('model', RandomForestRegressor(
                                      n_estimators=500, max_depth=None, min_samples_leaf=4,
                                      random_state=42, n_jobs=-1))]),
    }
    if HAVE_LGBM:
        models['LightGBM'] = Pipeline([('impute', SimpleImputer(strategy='median')),
                                       ('model', LGBMRegressor(
                                           n_estimators=1000, learning_rate=0.05,
                                           subsample=0.8, colsample_bytree=0.8,
                                           max_depth=-1, num_leaves=63,
                                           reg_alpha=0.0, reg_lambda=1.0,
                                           n_jobs=-1, random_state=42,
                                           verbosity=-1))])  # silence logs
    if HAVE_XGB:
        models['XGBoost'] = Pipeline([('impute', SimpleImputer(strategy='median')),
                                      ('model', XGBRegressor(
                                          n_estimators=1200, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.8,
                                          max_depth=8, min_child_weight=5,
                                          reg_alpha=0.0, reg_lambda=1.0,
                                          n_jobs=-1, random_state=42,
                                          tree_method='hist', enable_categorical=False,
                                          verbosity=0))])  # silence logs
    return models

def fit_with_compat(pipe, Xtr, ytr, fit_params_candidates):
    # Try fitting with several kwargs variants for broad version compatibility.
    last_err = None
    for fp in fit_params_candidates:
        try:
            pipe.fit(Xtr, ytr, **fp)
            return fp, None
        except TypeError as e:
            print(f"[WARN] fit kwargs not supported ({e}). Retrying with fewer kwargs...")
            last_err = e
        except Exception as e:
            # propagate non-TypeErrors (real training issues)
            raise
    # Fallback: fit without any extra kwargs
    pipe.fit(Xtr, ytr)
    return {}, last_err

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--target', default='y')
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--group', default='bag_path')
    ap.add_argument('--n-splits', type=int, default=5)
    ap.add_argument('--drop-col-nan-pct', type=float, default=0.5)
    ap.add_argument('--save-models', action='store_true')
    ap.add_argument('--early-stopping', action='store_true',
                    help='Enable early stopping for LightGBM/XGBoost with eval_set (callbacks-based)')
    ap.add_argument('--es-rounds', type=int, default=50, help='Early stopping rounds')
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    # Load data & features
    df, feat_cols, y = load_dataset(args.csv, target_col=args.target,
                                    drop_col_nan_pct=args.drop_col_nan_pct, verbose=True)
    # Save feature list used
    (outdir / 'features_used.txt').write_text('\n'.join(feat_cols), encoding='utf-8')

    groups = df[args.group].values if args.group in df.columns else np.arange(len(df))
    gkf = GroupKFold(n_splits=args.n_splits)

    models = build_models()
    print('[INFO] models:', ', '.join(models.keys()))

    records = []
    oof_rows = []

    for fold, (tr, va) in enumerate(gkf.split(df, y, groups)):
        Xtr, ytr = df.iloc[tr][feat_cols].values, y[tr]
        Xva, yva = df.iloc[va][feat_cols].values, y[va]

        for name, pipe in models.items():
            # Build fit_params candidates
            fit_params_list = [{}]
            if args.early_stopping and name == 'LightGBM' and HAVE_LGBM:
                fp = dict(model__eval_set=[(Xva, yva)],
                          model__eval_metric='rmse',
                          model__callbacks=[
                              lgb_early_stopping(stopping_rounds=args.es_rounds, verbose=False),
                              lgb_log_evaluation(period=0)
                          ])
                fit_params_list = [fp, {}]  # try callbacks, else plain
            elif args.early_stopping and name == 'XGBoost' and HAVE_XGB:
                if xgb_EarlyStopping is not None:
                    fp = dict(model__eval_set=[(Xva, yva)],
                              model__eval_metric='rmse',
                              model__callbacks=[xgb_EarlyStopping(rounds=args.es_rounds, save_best=True)])
                    fit_params_list = [fp, {}]
                else:
                    fit_params_list = [{}]

            used_params, warn_err = fit_with_compat(pipe, Xtr, ytr, fit_params_list)
            if used_params:
                print(f"[INFO] fold={fold} model={name} used early-stopping via callbacks.")
            elif args.early_stopping and name in ('LightGBM','XGBoost'):
                print(f"[INFO] fold={fold} model={name} early-stopping not applied (API unsupported); trained without it.")

            # Inference latency on validation
            t0 = time.perf_counter()
            pred = pipe.predict(Xva)
            t1 = time.perf_counter()
            latency_ms = (t1 - t0) / max(len(Xva), 1) * 1000.0

            # Metrics
            mae  = float(mean_absolute_error(yva, pred))
            rmse = float(np.sqrt(np.mean((yva - pred)**2)))
            try:
                r2 = float(r2_score(yva, pred))
            except Exception:
                r2 = float('nan')

            records.append(dict(fold=fold, model=name, MAE=mae, RMSE=rmse, R2=r2,
                                ms_per_sample=latency_ms, n_val=len(Xva), n_feat=len(feat_cols)))

            # Save model & importances
            if args.save_models:
                dump(pipe, outdir / f"{name}_fold{fold}.joblib")
                model = pipe.named_steps['model']
                save_importance(model, feat_cols, outdir / f"feature_importance_{name}_fold{fold}.csv")

            # OOF rows
            for i in range(len(yva)):
                oof_rows.append({
                    'fold': fold,
                    'model': name,
                    'bag_path': df.iloc[va[i]]['bag_path'],
                    'env': df.iloc[va[i]].get('env', None),
                    'speed': df.iloc[va[i]].get('speed', None),
                    'y_true': float(yva[i]),
                    'y_pred': float(pred[i])
                })

    # Save outputs
    cv = pd.DataFrame(records)
    cv.to_csv(outdir / 'cv_metrics.csv', index=False)
    pd.DataFrame(oof_rows).to_csv(outdir / 'oof_predictions.csv', index=False)

    print('\n[CV MEAN]')
    print(cv.groupby('model')[['MAE','RMSE','R2','ms_per_sample']].mean(numeric_only=True).round(4))
    print(f"Saved metrics to: {outdir / 'cv_metrics.csv'}")
    print(f"Saved OOF to: {outdir / 'oof_predictions.csv'}")
    print(f"Used features: {len(feat_cols)} -> {outdir / 'features_used.txt'}")


if __name__ == '__main__':
    main()
