"""資料載入、因果寬表建構與嚴格 <= T-1 的 133 維 HAR-EWMA-GJR 波動特徵工程。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    CLIP_LOG_RETURN,
    COMPANY_ASSETS,
    COMPANY_GROUP_BY_ASSET,
    COMPANY_GROUPS,
    FUTURE_OPTION_VALUE,
    HORIZON_DAYS,
    MACRO_ASSETS,
    MAX_ABS_RAW_LOG_RETURN,
    MIN_TRAIN_OBSERVATIONS,
    TRACKED_ASSETS,
    VOL_FLOOR,
)

SQRT_252 = float(np.sqrt(252.0))


@dataclass
class Sample:
    start_idx: int
    start_date: str
    anchor_date: str
    anchor_close: float
    anchor_vol: float
    vol20: float
    features: np.ndarray
    horizon_dates: list[str]
    actual_closes: list[float | None]
    cum_returns: list[float | None]
    fwd_rms_vol: float | None
    fwd_log_vol: float | None
    fwd_range_pct: float | None
    all_five_known: bool
    is_pure_future: bool = False
    display_start_date: str | None = None


@dataclass
class FeatureMeta:
    idx: int
    key: str
    tier: str  # "factor" (33 維核心) 或 "lag1" (100 維個股衝擊)
    kind: str
    asset: str | None = None
    group_index: int | None = None


@dataclass
class DatasetBundle:
    wide_df: pd.DataFrame
    train_dates: set[str]
    test_dates: set[str]
    train_samples: list[Sample]
    test_samples: list[Sample]
    test_all_starts: list[Sample]
    forecast_by_start_date: dict[str, Sample]
    schema: list[FeatureMeta]
    factor_count: int
    company_idx_map: dict[str, int]


def next_business_days(start_iso: str, count: int) -> list[str]:
    dt = date.fromisoformat(start_iso)
    out: list[str] = []
    while len(out) < count:
        dt += timedelta(days=1)
        if dt.weekday() < 5:
            out.append(dt.isoformat())
    return out


def compute_ewma_vol(ret_arr: np.ndarray, lam: float) -> np.ndarray:
    """嚴格因果 EWMA 波動率（僅使用過去到當日報酬）。"""
    n = len(ret_arr)
    out = np.empty(n, dtype=np.float64)
    v = 0.0004
    for i in range(n):
        x = ret_arr[i] if np.isfinite(ret_arr[i]) else 0.0
        v = lam * v + (1.0 - lam) * (x * x)
        out[i] = max(VOL_FLOOR, np.sqrt(v))
    return out


def compute_gjr_ewma_vol(ret_arr: np.ndarray, lam: float = 0.92, leverage: float = 0.48) -> np.ndarray:
    """非對稱 GJR-EWMA 波動率（下跌日衝擊權重放大 1.48 倍）。"""
    n = len(ret_arr)
    out = np.empty(n, dtype=np.float64)
    v = 0.0004
    for i in range(n):
        x = ret_arr[i] if np.isfinite(ret_arr[i]) else 0.0
        boost = (1.0 + leverage) if x < 0.0 else 1.0
        v = lam * v + (1.0 - lam) * boost * (x * x)
        out[i] = max(VOL_FLOOR, np.sqrt(v))
    return out


def compute_ewma_mean(val_arr: np.ndarray, alpha: float) -> np.ndarray:
    n = len(val_arr)
    out = np.empty(n, dtype=np.float64)
    m = 0.015
    for i in range(n):
        x = val_arr[i] if np.isfinite(val_arr[i]) else m
        m = alpha * x + (1.0 - alpha) * m
        out[i] = max(VOL_FLOOR, m)
    return out


def build_schema() -> tuple[list[FeatureMeta], int, dict[str, int]]:
    schema: list[FeatureMeta] = []

    def push(key: str, tier: str, kind: str, asset: str | None = None, group_index: int | None = None) -> int:
        idx = len(schema)
        schema.append(FeatureMeta(idx=idx, key=key, tier=tier, kind=kind, asset=asset, group_index=group_index))
        return idx

    # 1) TSMC HAR-EWMA-GJR 波動與槓桿（13 維）
    for key in [
        "log_ew82_rel", "log_ew97_rel", "log_gjr_rel",
        "log_vol5_rel", "log_vol20_rel", "log_vol60_rel",
        "log_abs_r1_rel", "neg_r1_rel", "neg_r5_rel",
        "past5_rng_rel", "bb_w_rel", "log_ew92_vs_yr", "rsi14",
    ]:
        push(key, "factor", "tsmc_vol")

    # 2) VIX 隱含波動與總經指標（9 維）
    for asset, key in [
        ("VIX 恐慌指數", "log_vix_rel"),
        ("VIX 恐慌指數", "log_vix_ma5_rel"),
        ("VIX 恐慌指數", "log_vix_ratio20"),
        ("費城半導體指數（SOX）", "log_sox_ew_rel"),
        ("SOXX（費半 ETF）", "abs_soxx_rel"),
        ("VanEck", "abs_smh_rel"),
        ("美元兌新台幣匯率（USD/TWD）", "abs_twd_r1"),
        ("美元兌日圓匯率（USD/JPY）", "abs_jpy_r1"),
        ("韓國匯率", "abs_krw_r1"),
    ]:
        push(key, "factor", "macro", asset=asset)

    # 3) 百大公司生態系離散度（4 維）
    for key in ["log_cs_ew_rel", "log_cs_std_rel", "log_cs_abs_rel", "cs_breadth"]:
        push(key, "factor", "ecosystem")

    # 4) 七大產業族群 EWMA 波動（7 維）
    for g_idx in range(len(COMPANY_GROUPS)):
        push(f"grp{g_idx + 1}_ew_rel", "factor", "group", group_index=g_idx)

    factor_count = len(schema)  # 33 維核心波動因子

    # 5) 100 家影響力公司個股單日相對衝擊（Tier 2，分層正則化強力收縮）
    company_idx_map: dict[str, int] = {}
    for asset in COMPANY_ASSETS:
        company_idx_map[asset] = push(f"abs_{asset}", "lag1", "company_shock", asset=asset)

    return schema, factor_count, company_idx_map


def load_and_build_dataset(train_path: Path, test_path: Path) -> DatasetBundle:
    """讀取 80/20 CSV，建構嚴格因果寬表與所有訓練/測試視窗樣本。"""
    tr_df = pd.read_csv(train_path, encoding="utf-8-sig")
    te_df = pd.read_csv(test_path, encoding="utf-8-sig")

    tracked_set = set(TRACKED_ASSETS)
    tr_df = tr_df[tr_df["資產"].isin(tracked_set) & (tr_df["收盤價"] > 0)].copy()
    te_df = te_df[te_df["資產"].isin(tracked_set) & (te_df["收盤價"] > 0)].copy()

    train_dates = set(tr_df.loc[tr_df["資產"] == "TSMC", "日期"].astype(str))
    test_dates = set(te_df.loc[te_df["資產"] == "TSMC", "日期"].astype(str))

    full_df = pd.concat([tr_df[["資產", "日期", "收盤價"]], te_df[["資產", "日期", "收盤價"]]], ignore_index=True)
    full_df["日期"] = full_df["日期"].astype(str)
    full_df["收盤價"] = pd.to_numeric(full_df["收盤價"], errors="coerce")
    full_df = full_df.dropna(subset=["收盤價"])

    wide_raw = full_df.pivot_table(index="日期", columns="資產", values="收盤價", aggfunc="last").sort_index()
    for col in TRACKED_ASSETS:
        if col not in wide_raw.columns:
            wide_raw[col] = np.nan
    wide_raw = wide_raw[TRACKED_ASSETS]

    # 僅在 TSMC 開盤日切齊，其他跨市場資產採「嚴格向前填補」避免未來洩漏
    tsmc_valid = wide_raw["TSMC"].dropna().index
    wide_df = wide_raw.ffill().loc[tsmc_valid].copy()
    wide_df["TSMC"] = wide_raw.loc[tsmc_valid, "TSMC"]

    dates = wide_df.index.to_numpy(dtype=str)
    tsmc_close = wide_df["TSMC"].to_numpy(dtype=np.float64)
    n = len(wide_df)

    # 計算各資產安全單日對數報酬（濾除 OTC 壞報價 |r| > 0.6 並截斷於 [-0.25, 0.25]）
    raw_lr = np.log(wide_df / wide_df.shift(1))
    tsmc_ret = np.full(n, np.nan, dtype=np.float64)
    tsmc_ret[1:] = np.log(tsmc_close[1:] / tsmc_close[:-1])

    safe_lr = raw_lr.where(raw_lr.abs() <= MAX_ABS_RAW_LOG_RETURN).clip(-CLIP_LOG_RETURN, CLIP_LOG_RETURN)
    sox_ret = safe_lr["費城半導體指數（SOX）"].to_numpy(dtype=np.float64)

    comp_lr_mat = safe_lr[COMPANY_ASSETS].to_numpy(dtype=np.float64)
    valid_cnt = np.sum(np.isfinite(comp_lr_mat), axis=1)
    cs_std = np.full(n, np.nan, dtype=np.float64)
    cs_abs = np.full(n, np.nan, dtype=np.float64)
    cs_breadth = np.full(n, np.nan, dtype=np.float64)
    mask10 = valid_cnt >= 10
    if np.any(mask10):
        sub = comp_lr_mat[mask10]
        cs_std[mask10] = np.maximum(VOL_FLOOR, np.nanstd(sub, axis=1))
        cs_abs[mask10] = np.maximum(VOL_FLOOR, np.nanmean(np.abs(sub), axis=1))
        cs_breadth[mask10] = np.nansum(sub > 0.0, axis=1) / valid_cnt[mask10]

    ew82 = compute_ewma_vol(tsmc_ret, 0.82)
    ew92 = compute_ewma_vol(tsmc_ret, 0.92)
    ew97 = compute_ewma_vol(tsmc_ret, 0.97)
    ew252 = compute_ewma_vol(tsmc_ret, 0.992)
    gjr92 = compute_gjr_ewma_vol(tsmc_ret, 0.92, 0.48)
    sox_ew90 = compute_ewma_vol(sox_ret, 0.90)
    cs_ew90 = compute_ewma_mean(cs_std, 0.12)

    group_ew90 = []
    for g in COMPANY_GROUPS:
        gm = safe_lr[g["assets"]].mean(axis=1).to_numpy(dtype=np.float64)
        group_ew90.append(compute_ewma_vol(gm, 0.90))

    # 預先計算滾動統計（全嚴格因果 <= anchorIdx）
    tsmc_ret_s = pd.Series(tsmc_ret)
    vol5_arr = tsmc_ret_s.rolling(5, min_periods=3).std(ddof=0).clip(lower=VOL_FLOOR).to_numpy(dtype=np.float64)
    vol20_arr = tsmc_ret_s.rolling(20, min_periods=3).std(ddof=0).clip(lower=VOL_FLOOR).to_numpy(dtype=np.float64)
    vol60_arr = tsmc_ret_s.rolling(60, min_periods=3).std(ddof=0).clip(lower=VOL_FLOOR).to_numpy(dtype=np.float64)

    tsmc_s = pd.Series(tsmc_close)
    max5_arr = tsmc_s.rolling(5).max().to_numpy(dtype=np.float64)
    min5_arr = tsmc_s.rolling(5).min().to_numpy(dtype=np.float64)
    ma20_arr = tsmc_s.rolling(20).mean().to_numpy(dtype=np.float64)
    std20_arr = tsmc_s.rolling(20).std(ddof=0).to_numpy(dtype=np.float64)

    diff_s = tsmc_s.diff()
    gains14 = diff_s.clip(lower=0.0).rolling(14).sum().to_numpy(dtype=np.float64)
    losses14 = (-diff_s.clip(upper=0.0)).rolling(14).sum().to_numpy(dtype=np.float64)
    rsi14_arr = np.where(
        (gains14 == 0) & (losses14 == 0),
        50.0,
        np.where(losses14 == 0, 100.0, 100.0 - 100.0 / (1.0 + gains14 / np.where(losses14 == 0, 1.0, losses14))),
    )

    vix_s = wide_df["VIX 恐慌指數"].clip(lower=5.0)
    vix_arr = vix_s.to_numpy(dtype=np.float64)
    vix_ma5_arr = vix_s.rolling(5, min_periods=1).mean().to_numpy(dtype=np.float64)
    vix_ma20_arr = vix_s.rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)

    abs_soxx = safe_lr["SOXX（費半 ETF）"].abs().to_numpy(dtype=np.float64)
    abs_smh = safe_lr["VanEck"].abs().to_numpy(dtype=np.float64)
    abs_twd = safe_lr["美元兌新台幣匯率（USD/TWD）"].abs().to_numpy(dtype=np.float64)
    abs_jpy = safe_lr["美元兌日圓匯率（USD/JPY）"].abs().to_numpy(dtype=np.float64)
    abs_krw = safe_lr["韓國匯率"].abs().to_numpy(dtype=np.float64)
    abs_comp_mat = np.abs(comp_lr_mat)

    schema, factor_count, company_idx_map = build_schema()
    total_p = len(schema)

    def extract_at_anchor(anchor_idx: int) -> tuple[np.ndarray, float, float] | None:
        if anchor_idx < 60:
            return None
        v5, v20, v60 = vol5_arr[anchor_idx], vol20_arr[anchor_idx], vol60_arr[anchor_idx]
        if not (np.isfinite(v5) and np.isfinite(v20) and np.isfinite(v60)):
            return None

        anc_vol = ew92[anchor_idx]
        p1 = tsmc_close[anchor_idx]
        r1 = tsmc_ret[anchor_idx]
        r5 = np.log(p1 / tsmc_close[anchor_idx - 5])

        feats = np.full(total_p, np.nan, dtype=np.float64)
        feats[0] = np.log(ew82[anchor_idx] / anc_vol)
        feats[1] = np.log(ew97[anchor_idx] / anc_vol)
        feats[2] = np.log(gjr92[anchor_idx] / anc_vol)
        feats[3] = np.log(v5 / anc_vol)
        feats[4] = np.log(v20 / anc_vol)
        feats[5] = np.log(v60 / anc_vol)
        feats[6] = np.log(max(0.002, abs(r1)) / anc_vol)
        feats[7] = max(0.0, -r1) / anc_vol
        feats[8] = max(0.0, -r5) / (anc_vol * np.sqrt(5.0))
        feats[9] = ((max5_arr[anchor_idx] - min5_arr[anchor_idx]) / p1) / (anc_vol * np.sqrt(5.0))
        feats[10] = ((4.0 * std20_arr[anchor_idx]) / ma20_arr[anchor_idx]) / (anc_vol * 4.0) if ma20_arr[anchor_idx] > 0 else 0.0
        feats[11] = np.log(anc_vol / ew252[anchor_idx])
        feats[12] = rsi14_arr[anchor_idx] / 100.0

        cur_vix = vix_arr[anchor_idx]
        vix_d = cur_vix / (100.0 * SQRT_252) if np.isfinite(cur_vix) else np.nan
        vix_ma5_d = vix_ma5_arr[anchor_idx] / (100.0 * SQRT_252) if np.isfinite(vix_ma5_arr[anchor_idx]) else np.nan
        feats[13] = np.log(vix_d / anc_vol) if np.isfinite(vix_d) else np.nan
        feats[14] = np.log(vix_ma5_d / anc_vol) if np.isfinite(vix_ma5_d) else np.nan
        feats[15] = np.log(cur_vix / vix_ma20_arr[anchor_idx]) if (np.isfinite(cur_vix) and np.isfinite(vix_ma20_arr[anchor_idx])) else np.nan
        feats[16] = np.log(sox_ew90[anchor_idx] / anc_vol)
        feats[17] = abs_soxx[anchor_idx] / anc_vol if np.isfinite(abs_soxx[anchor_idx]) else np.nan
        feats[18] = abs_smh[anchor_idx] / anc_vol if np.isfinite(abs_smh[anchor_idx]) else np.nan
        feats[19] = abs_twd[anchor_idx]
        feats[20] = abs_jpy[anchor_idx]
        feats[21] = abs_krw[anchor_idx]

        feats[22] = np.log(cs_ew90[anchor_idx] / anc_vol)
        feats[23] = np.log(cs_std[anchor_idx] / anc_vol) if np.isfinite(cs_std[anchor_idx]) else np.nan
        feats[24] = np.log(cs_abs[anchor_idx] / anc_vol) if np.isfinite(cs_abs[anchor_idx]) else np.nan
        feats[25] = cs_breadth[anchor_idx]

        for g_idx in range(len(COMPANY_GROUPS)):
            feats[26 + g_idx] = np.log(group_ew90[g_idx][anchor_idx] / anc_vol)

        feats[factor_count:] = abs_comp_mat[anchor_idx] / anc_vol
        return feats, float(anc_vol), float(v20)

    train_samples: list[Sample] = []
    test_samples: list[Sample] = []
    test_all_starts: list[Sample] = []
    forecast_by_start_date: dict[str, Sample] = {}

    for start_idx in range(61, n):
        anchor_idx = start_idx - 1
        ext = extract_at_anchor(anchor_idx)
        if ext is None:
            continue
        feats, anc_vol, v20 = ext
        start_date = dates[start_idx]
        is_train = start_date in train_dates
        is_test = start_date in test_dates
        if not (is_train or is_test):
            continue

        anchor_date = dates[anchor_idx]
        anchor_close = float(tsmc_close[anchor_idx])

        horizon_dates: list[str] = []
        actual_closes: list[float | None] = []
        step_returns: list[float | None] = []
        cum_returns: list[float | None] = []
        all_five_in_train = True
        all_five_known = True
        last_known_date = anchor_date

        for h in range(HORIZON_DAYS):
            idx = start_idx + h
            if idx < n:
                dt = dates[idx]
                c = float(tsmc_close[idx])
                prev_c = float(tsmc_close[idx - 1])
                horizon_dates.append(dt)
                actual_closes.append(c)
                step_returns.append(float(np.log(c / prev_c)))
                cum_returns.append(float(np.log(c / anchor_close)))
                last_known_date = dt
                if dt not in train_dates:
                    all_five_in_train = False
            else:
                all_five_known = False
                all_five_in_train = False
                for fdt in next_business_days(last_known_date, HORIZON_DAYS - h):
                    horizon_dates.append(fdt)
                    actual_closes.append(None)
                    step_returns.append(None)
                    cum_returns.append(None)
                break

        fwd_rms_vol = None
        fwd_log_vol = None
        fwd_range_pct = None
        if all_five_known:
            sr_arr = np.array(step_returns, dtype=np.float64)
            cl_arr = np.array(actual_closes, dtype=np.float64)
            fwd_rms_vol = float(max(VOL_FLOOR, np.sqrt(np.mean(sr_arr ** 2))))
            fwd_log_vol = float(np.log(fwd_rms_vol))
            fwd_range_pct = float((np.max(cl_arr) - np.min(cl_arr)) / anchor_close)

        sample = Sample(
            start_idx=start_idx,
            start_date=start_date,
            anchor_date=anchor_date,
            anchor_close=anchor_close,
            anchor_vol=anc_vol,
            vol20=v20,
            features=feats,
            horizon_dates=horizon_dates,
            actual_closes=actual_closes,
            cum_returns=cum_returns,
            fwd_rms_vol=fwd_rms_vol,
            fwd_log_vol=fwd_log_vol,
            fwd_range_pct=fwd_range_pct,
            all_five_known=all_five_known,
        )

        if is_train and all_five_in_train and all_five_known:
            train_samples.append(sample)
        elif is_test:
            if all_five_known:
                test_samples.append(sample)
            test_all_starts.append(sample)
            forecast_by_start_date[start_date] = sample

    # 純未來 5 個交易日（讀取最後一個已知交易日）
    last_ext = extract_at_anchor(n - 1)
    if last_ext is not None:
        feats, anc_vol, v20 = last_ext
        last_dt = dates[n - 1]
        fut_dates = next_business_days(last_dt, HORIZON_DAYS)
        fut_sample = Sample(
            start_idx=n,
            start_date=FUTURE_OPTION_VALUE,
            display_start_date=fut_dates[0],
            anchor_date=last_dt,
            anchor_close=float(tsmc_close[n - 1]),
            anchor_vol=anc_vol,
            vol20=v20,
            features=feats,
            horizon_dates=fut_dates,
            actual_closes=[None] * HORIZON_DAYS,
            cum_returns=[None] * HORIZON_DAYS,
            fwd_rms_vol=None,
            fwd_log_vol=None,
            fwd_range_pct=None,
            all_five_known=False,
            is_pure_future=True,
        )
        test_all_starts.append(fut_sample)
        forecast_by_start_date[FUTURE_OPTION_VALUE] = fut_sample

    return DatasetBundle(
        wide_df=wide_df,
        train_dates=train_dates,
        test_dates=test_dates,
        train_samples=train_samples,
        test_samples=test_samples,
        test_all_starts=test_all_starts,
        forecast_by_start_date=forecast_by_start_date,
        schema=schema,
        factor_count=factor_count,
        company_idx_map=company_idx_map,
    )


def fit_feature_stats(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """僅於訓練集計算 Z-score 標準化參數，樣本不足者自動標記 active=False（如晚上市的 ARM）。"""
    X = np.vstack([s.features for s in samples])
    valid_counts = np.sum(np.isfinite(X), axis=0)
    means = np.zeros(X.shape[1], dtype=np.float64)
    scales = np.ones(X.shape[1], dtype=np.float64)
    active = np.zeros(X.shape[1], dtype=bool)

    for j in range(X.shape[1]):
        if valid_counts[j] < MIN_TRAIN_OBSERVATIONS:
            continue
        col = X[:, j]
        col = col[np.isfinite(col)]
        mu = float(np.mean(col))
        sd = float(np.std(col, ddof=0))
        if sd >= 1e-10:
            means[j] = mu
            scales[j] = sd
            active[j] = True
    return means, scales, active


def build_standardized_matrix(
    samples: list[Sample],
    means: np.ndarray,
    scales: np.ndarray,
    active: np.ndarray,
) -> np.ndarray:
    X = np.vstack([s.features for s in samples])
    Z = np.zeros_like(X, dtype=np.float64)
    for j in range(X.shape[1]):
        if not active[j]:
            continue
        col = X[:, j]
        mask = np.isfinite(col)
        Z[mask, j] = np.clip((col[mask] - means[j]) / scales[j], -5.0, 5.0)
    return Z
