"""完整三引擎訓練、校準、因果 Online ACI 推論與全測試集快取流程。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibration import (
    BandSpec,
    calibrate_asymmetric_bands,
    compute_causal_aci_scales,
    evaluate_range_model,
    ratio_to_log_vol,
    select_ensemble_weights,
)
from config import FUTURE_OPTION_VALUE, HORIZON_DAYS, resolve_data_paths
from features import (
    DatasetBundle,
    Sample,
    build_standardized_matrix,
    fit_feature_stats,
    load_and_build_dataset,
)
from models import HierarchicalHuberRidge, HistogramHuberGBDT, ResidualHuberNN


@dataclass
class DayForecast:
    day: int
    date: str
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    actual_close: float | None


@dataclass
class DateForecastResult:
    sample: Sample
    days: list[DayForecast]
    pred_daily_vol: float
    pred_swing_pct: float


@dataclass
class PipelineResult:
    bundle: DatasetBundle
    weights: dict[str, float]
    eval_ens: dict
    eval_ridge: dict
    eval_gbdt: dict
    eval_nn: dict
    eval_base: dict
    forecast_map: dict[str, DateForecastResult]
    day1_band_by_date: dict[str, tuple[float, float]]
    top_companies: list[dict]
    active_company_count: int
    nn_best_epoch: int


def run_full_pipeline(epochs: int = 25) -> PipelineResult:
    train_path, test_path = resolve_data_paths()
    bundle = load_and_build_dataset(train_path, test_path)

    train_samples = bundle.train_samples
    test_samples = bundle.test_samples
    test_all_starts = bundle.test_all_starts
    nn_p = bundle.factor_count

    # 1. 訓練集內部再切分：前 85% 內部訓練 + 4 天 Embargo 隔離期 + 後 15% 驗證集
    val_start = int(len(train_samples) * 0.85)
    inner_train = train_samples[: val_start - 4]
    val_samples = train_samples[val_start:]

    mu_in, sd_in, act_in = fit_feature_stats(inner_train)
    Z_in = build_standardized_matrix(inner_train, mu_in, sd_in, act_in)
    Z_va = build_standardized_matrix(val_samples, mu_in, sd_in, act_in)

    y_in = np.array([s.fwd_log_vol - np.log(s.anchor_vol) for s in inner_train], dtype=np.float64)
    y_va = np.array([s.fwd_log_vol - np.log(s.anchor_vol) for s in val_samples], dtype=np.float64)

    # 2. 訓練三引擎（於內部訓練集）
    in_ridge = HierarchicalHuberRidge().fit(Z_in, y_in, bundle.schema)
    val_ridge = in_ridge.predict(Z_va)

    in_gbdt = HistogramHuberGBDT().fit(Z_in[:, :nn_p], y_in)
    val_gbdt = in_gbdt.predict(Z_va[:, :nn_p])

    in_nn = ResidualHuberNN().fit(Z_in[:, :nn_p], y_in, Z_va[:, :nn_p], y_va, epochs=epochs)
    val_nn = in_nn.predict(Z_va[:, :nn_p])
    nn_best_epoch = in_nn.best_epoch_

    # 3. 驗證集自動配權與非對稱分位數校準
    weights = select_ensemble_weights(val_samples, val_ridge, val_gbdt, val_nn)
    val_ens = weights["ridge"] * val_ridge + weights["gbdt"] * val_gbdt + weights["nn"] * val_nn

    ens_bands, ens_mult = calibrate_asymmetric_bands(val_samples, np.exp(ratio_to_log_vol(val_samples, val_ens)))
    ridge_bands, ridge_mult = calibrate_asymmetric_bands(val_samples, np.exp(ratio_to_log_vol(val_samples, val_ridge)))
    gbdt_bands, gbdt_mult = calibrate_asymmetric_bands(val_samples, np.exp(ratio_to_log_vol(val_samples, val_gbdt)))
    nn_bands, nn_mult = calibrate_asymmetric_bands(val_samples, np.exp(ratio_to_log_vol(val_samples, val_nn)))
    base_bands, base_mult = calibrate_asymmetric_bands(
        val_samples, np.array([s.vol20 for s in val_samples], dtype=np.float64)
    )

    # 4. 使用完整 80% 訓練集重訓三引擎（包含 2020～2022 高波動期）
    mu_full, sd_full, act_full = fit_feature_stats(train_samples)
    Z_tr_full = build_standardized_matrix(train_samples, mu_full, sd_full, act_full)
    Z_te_full = build_standardized_matrix(test_samples, mu_full, sd_full, act_full)
    y_tr_full = np.array([s.fwd_log_vol - np.log(s.anchor_vol) for s in train_samples], dtype=np.float64)

    final_ridge = HierarchicalHuberRidge().fit(Z_tr_full, y_tr_full, bundle.schema)
    final_gbdt = HistogramHuberGBDT().fit(Z_tr_full[:, :nn_p], y_tr_full)
    final_nn = ResidualHuberNN().fit(Z_tr_full[:, :nn_p], y_tr_full, epochs=nn_best_epoch)

    te_ridge = final_ridge.predict(Z_te_full)
    te_gbdt = final_gbdt.predict(Z_te_full[:, :nn_p])
    te_nn = final_nn.predict(Z_te_full[:, :nn_p])
    te_ens = weights["ridge"] * te_ridge + weights["gbdt"] * te_gbdt + weights["nn"] * te_nn

    eval_ens = evaluate_range_model(test_samples, ratio_to_log_vol(test_samples, te_ens), ens_bands, ens_mult, True)
    eval_ridge = evaluate_range_model(test_samples, ratio_to_log_vol(test_samples, te_ridge), ridge_bands, ridge_mult, True)
    eval_gbdt = evaluate_range_model(test_samples, ratio_to_log_vol(test_samples, te_gbdt), gbdt_bands, gbdt_mult, True)
    eval_nn = evaluate_range_model(test_samples, ratio_to_log_vol(test_samples, te_nn), nn_bands, nn_mult, True)
    eval_base = evaluate_range_model(
        test_samples,
        np.log(np.array([s.vol20 for s in test_samples], dtype=np.float64)),
        base_bands,
        base_mult,
        False,
    )

    # 5. 一次性預計算所有測試起始日 + 純未來 5 日（套用嚴格因果 Online ACI）
    Z_all_full = build_standardized_matrix(test_all_starts, mu_full, sd_full, act_full)
    all_ratio = (
        weights["ridge"] * final_ridge.predict(Z_all_full)
        + weights["gbdt"] * final_gbdt.predict(Z_all_full[:, :nn_p])
        + weights["nn"] * final_nn.predict(Z_all_full[:, :nn_p])
    )
    all_pred_vol = np.exp(ratio_to_log_vol(test_all_starts, all_ratio))
    all_aci_scales = compute_causal_aci_scales(test_all_starts, all_pred_vol, ens_bands, eta=0.015)

    forecast_map: dict[str, DateForecastResult] = {}
    day1_band_by_date: dict[str, tuple[float, float]] = {}

    for i, s in enumerate(test_all_starts):
        pv = float(all_pred_vol[i])
        days: list[DayForecast] = []
        for h in range(HORIZON_DAYS):
            b: BandSpec = ens_bands[h]
            eff_v = pv * float(all_aci_scales[h, i])
            anc = s.anchor_close
            days.append(
                DayForecast(
                    day=h + 1,
                    date=s.horizon_dates[h],
                    p10=anc * float(np.exp(b.q10 * eff_v)),
                    p25=anc * float(np.exp(b.q25 * eff_v)),
                    p50=anc * float(np.exp(b.q50 * eff_v)),
                    p75=anc * float(np.exp(b.q75 * eff_v)),
                    p90=anc * float(np.exp(b.q90 * eff_v)),
                    actual_close=s.actual_closes[h],
                )
            )
        forecast_map[s.start_date] = DateForecastResult(
            sample=s,
            days=days,
            pred_daily_vol=pv,
            pred_swing_pct=pv * ens_mult * 100.0,
        )
        if not s.is_pure_future:
            day1_band_by_date[s.start_date] = (days[0].p10, days[0].p90)

    active_company_count = sum(1 for idx in bundle.company_idx_map.values() if act_full[idx])

    return PipelineResult(
        bundle=bundle,
        weights=weights,
        eval_ens=eval_ens,
        eval_ridge=eval_ridge,
        eval_gbdt=eval_gbdt,
        eval_nn=eval_nn,
        eval_base=eval_base,
        forecast_map=forecast_map,
        day1_band_by_date=day1_band_by_date,
        top_companies=final_ridge.top_company_weights(bundle.company_idx_map, top_k=15),
        active_company_count=active_company_count,
        nn_best_epoch=nn_best_epoch,
    )
