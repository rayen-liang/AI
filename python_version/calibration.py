"""非對稱共形分位數校準、驗證集自動配權、嚴格因果 Online ACI 與測試集評分模組。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import HORIZON_DAYS
from features import Sample


@dataclass
class BandSpec:
    q10: float
    q25: float
    q50: float
    q75: float
    q90: float


def ratio_to_log_vol(samples: list[Sample], ratio_pred: np.ndarray) -> np.ndarray:
    anc = np.array([s.anchor_vol for s in samples], dtype=np.float64)
    return np.clip(np.log(anc) + ratio_pred, -6.0, -1.2)


def select_ensemble_weights(
    val_samples: list[Sample],
    p_ridge: np.ndarray,
    p_gbdt: np.ndarray,
    p_nn: np.ndarray,
    prior: tuple[float, float, float] = (0.35, 0.30, 0.35),
) -> dict[str, float]:
    """嚴格於 80% 訓練集內的驗證集上，同時優化 Winkler 區間評分與對數波動 MSE。"""
    n = len(val_samples)
    anc = np.array([s.anchor_vol for s in val_samples], dtype=np.float64)
    y_true = np.array([s.fwd_log_vol - np.log(s.anchor_vol) for s in val_samples], dtype=np.float64)
    cum_mat = np.array([[s.cum_returns[h] for h in range(HORIZON_DAYS)] for s in val_samples], dtype=np.float64)

    best_obj = float("inf")
    best_w = {"ridge": prior[0], "gbdt": prior[1], "nn": prior[2]}

    for wr_i in range(11):
        wr = wr_i / 10.0
        for wg_i in range(11 - wr_i):
            wg = wg_i / 10.0
            wn = (10 - wr_i - wg_i) / 10.0
            pred = wr * p_ridge + wg * p_gbdt + wn * p_nn
            mse = float(np.mean((y_true - pred) ** 2))
            pv = np.exp(np.clip(np.log(anc) + pred, -6.0, -1.2))

            wink_total = 0.0
            for h in range(HORIZON_DAYS):
                sr = cum_mat[:, h] / pv
                q10 = float(np.quantile(sr, 0.10))
                q90 = float(np.quantile(sr, 0.90))
                lo = q10 * pv
                hi = q90 * pv
                yt = cum_mat[:, h]
                pen = np.where(yt < lo, lo - yt, np.where(yt > hi, yt - hi, 0.0)) * 10.0
                wink_total += float(np.mean((hi - lo) + pen))
            wink = wink_total / HORIZON_DAYS

            pen_prior = 0.008 * ((wr - prior[0]) ** 2 + (wg - prior[1]) ** 2 + (wn - prior[2]) ** 2)
            obj = wink + 0.25 * mse + pen_prior
            if obj < best_obj:
                best_obj = obj
                best_w = {"ridge": wr, "gbdt": wg, "nn": wn}

    return best_w


def calibrate_asymmetric_bands(
    val_samples: list[Sample],
    val_pred_vol: np.ndarray,
) -> tuple[list[BandSpec], float]:
    """零漂移非對稱經驗分位數校準，自然保留股市緩漲急跌厚尾特性。"""
    bands: list[BandSpec] = []
    for h in range(HORIZON_DAYS):
        sr = np.array([s.cum_returns[h] for s in val_samples], dtype=np.float64) / val_pred_vol
        bands.append(
            BandSpec(
                q10=float(np.quantile(sr, 0.10)),
                q25=float(np.quantile(sr, 0.25)),
                q50=float(np.quantile(sr, 0.50)),
                q75=float(np.quantile(sr, 0.75)),
                q90=float(np.quantile(sr, 0.90)),
            )
        )
    rng_ratios = np.array([s.fwd_range_pct for s in val_samples], dtype=np.float64) / val_pred_vol
    range_multiplier = float(np.quantile(rng_ratios, 0.50))
    return bands, range_multiplier


def compute_causal_aci_scales(
    samples: list[Sample],
    pred_vol: np.ndarray,
    bands: list[BandSpec],
    eta: float = 0.015,
) -> np.ndarray:
    """嚴格因果線上自適應共形推論（Online ACI）：
    在索引 i、第 h 天僅讀取 lag_idx = i - (h + 1) 已於 <= T-1 結束的視窗命中結果。
    """
    n = len(samples)
    scales = np.ones((HORIZON_DAYS, n), dtype=np.float64)

    for h in range(HORIZON_DAYS):
        b = bands[h]
        scale = 1.0
        hits = np.zeros(n, dtype=np.int8)
        for i in range(n):
            lag_idx = i - (h + 1)
            if lag_idx >= 0 and samples[lag_idx].actual_closes[h] is not None and eta > 0.0:
                miss = 0.0 if hits[lag_idx] else 1.0
                scale = float(np.clip(scale * np.exp(eta * (miss - 0.20)), 0.74, 1.38))
            scales[h, i] = scale
            if samples[i].actual_closes[h] is not None:
                yt = samples[i].cum_returns[h]
                lo = b.q10 * pred_vol[i] * scale
                hi = b.q90 * pred_vol[i] * scale
                hits[i] = 1 if (lo <= yt <= hi) else 0
    return scales


def evaluate_range_model(
    samples: list[Sample],
    pred_log_vol: np.ndarray,
    bands: list[BandSpec],
    range_multiplier: float,
    use_aci: bool = True,
) -> dict:
    n = len(samples)
    pred_vol = np.exp(pred_log_vol)
    aci_scales = compute_causal_aci_scales(samples, pred_vol, bands, eta=0.015 if use_aci else 0.0)

    y_lv = np.array([s.fwd_log_vol for s in samples], dtype=np.float64)
    y_rng = np.array([s.fwd_range_pct for s in samples], dtype=np.float64)
    ss_tot_vol = float(np.sum((y_lv - np.mean(y_lv)) ** 2))
    vol_r2 = 1.0 - float(np.sum((y_lv - pred_log_vol) ** 2)) / ss_tot_vol if ss_tot_vol > 0 else 0.0
    range_mae_pct = float(np.mean(np.abs(pred_vol * range_multiplier - y_rng))) * 100.0

    per_horizon = []
    tot_cov80 = tot_cov50 = tot_w80 = tot_wink = 0.0
    for h in range(HORIZON_DAYS):
        b = bands[h]
        eff_v = pred_vol * aci_scales[h]
        yt = np.array([s.cum_returns[h] for s in samples], dtype=np.float64)
        lo80, hi80 = b.q10 * eff_v, b.q90 * eff_v
        lo50, hi50 = b.q25 * eff_v, b.q75 * eff_v
        cov80 = float(np.mean((yt >= lo80) & (yt <= hi80))) * 100.0
        cov50 = float(np.mean((yt >= lo50) & (yt <= hi50))) * 100.0
        width80 = float(np.mean(np.exp(hi80) - np.exp(lo80))) * 100.0
        pen = np.where(yt < lo80, lo80 - yt, np.where(yt > hi80, yt - hi80, 0.0)) * 10.0
        wink = float(np.mean((hi80 - lo80) + pen)) * 100.0
        per_horizon.append({
            "day": h + 1,
            "cov80": cov80,
            "cov50": cov50,
            "avg_width80_pct": width80,
            "winkler_pct": wink,
        })
        tot_cov80 += cov80
        tot_cov50 += cov50
        tot_w80 += width80
        tot_wink += wink

    return {
        "per_horizon": per_horizon,
        "vol_r2": vol_r2,
        "range_mae_pct": range_mae_pct,
        "coverage80": tot_cov80 / HORIZON_DAYS,
        "coverage50": tot_cov50 / HORIZON_DAYS,
        "avg_width80_pct": tot_w80 / HORIZON_DAYS,
        "winkler_pct": tot_wink / HORIZON_DAYS,
    }
