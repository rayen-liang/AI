"""
台積電 5 日起伏範圍預測系統（單一獨立 Python 完整版）
========================================================
包含：
  1. 80% 訓練 / 20% 測試嚴格切分資料載入與 <= T-1 特徵工程（108 檔資產、133 維特徵）
  2. 引擎 1：分層 Huber-Ridge 線性回歸（HierarchicalHuberRidge）
  3. 引擎 2：8-bin 直方圖 Huber GBDT 決策樹（HistogramHuberGBDT）
  4. 引擎 3：三種子殘差 Huber 神經網路（ResidualHuberNN）
  5. 非對稱共形校準 ＋ 嚴格因果 Online ACI ＋ 準確率計算
  6. 使用者輸入日期 → 輸出「預測區間 vs 實際收盤價」圖表（SVG / PNG）與完整準確率報告

執行方式：
  互動模式（手動輸入日期）：python stock_predict_single.py
  指令模式（直接指定日期）：python stock_predict_single.py --date 2026-11-20
  預估最新未來 5 日      ：python stock_predict_single.py --date future
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
import html
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

# =============================================================================
# 0. 基本設定與 108 檔資產清單
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_CANDIDATE_DIRS = [BASE_DIR, BASE_DIR.parent / "AI", BASE_DIR.parent]
TRAIN_FILENAME = "股票資訊_訓練集80%.csv"
TEST_FILENAME = "股票資訊_測試集20%.csv"

HORIZON_DAYS = 5
FUTURE_KEY = "__NEXT_5_FUTURE__"
VOL_FLOOR = 0.003
SQRT_252 = float(np.sqrt(252.0))

COMPANY_GROUPS = [
    ("1. 核心大客戶/IC設計", [
        "Apple", "NVIDIA", "AMD", "Broadcom", "Qualcomm",
        "聯發科 (MediaTek)", "英特爾 (Intel)", "邁威爾 (Marvell)", "安謀 (Arm Holdings)",
        "索尼 (Sony Group)", "恩智浦 (NXP Semi)", "英飛凌 (Infineon)", "亞德諾 (Analog Devices)",
        "芯源系統 (Monolithic Power)", "思睿邏輯 (Cirrus Logic)", "思佳訊 (Skyworks)",
        "萊迪思 (Lattice Semi)", "世芯-KY (Alchip)", "創意 (Global Unichip)",
        "瑞昱 (Realtek)", "聯詠 (Novatek)", "藍巴斯 (Rambus)",
    ]),
    ("2. 雲端AI資本支出巨頭", [
        "微軟 (Microsoft)", "Alphabet (Google)", "亞馬遜 (Amazon)", "Meta Platforms",
        "特斯拉 (Tesla)", "甲骨文 (Oracle)", "思科 (Cisco Systems)", "Arista Networks",
        "戴爾 (Dell Tech)", "Supermicro（美超微）", "騰訊 (Tencent)", "小米 (Xiaomi)",
    ]),
    ("3. 上游設備/EDA/量測", [
        "ASML", "Applied Materials", "Lam Research", "KLA（科磊）",
        "新思科技 (Synopsys)", "益華電腦 (Cadence)", "東京威力科創 (Tokyo Electron)",
        "愛德萬測試 (Advantest)", "迪思科 (Disco Corp)", "Lasertec",
        "ASM International", "貝思半導體 (BE Semi)", "VAT Group", "Teradyne（泰瑞達）",
        "Onto Innovation", "Camtek", "Nova Ltd.", "MKS Instruments",
        "FormFactor", "庫力索法 (Kulicke & Soffa)",
    ]),
    ("4. 上游材料/矽晶圓/氣體", [
        "信越化學 (Shin-Etsu)", "勝高 (SUMCO)", "豪雅 (Hoya Corp)", "台光電 (Elite Material)",
        "英特格 (Entegris)", "林德集團 (Linde)", "空氣產品 (Air Products)",
        "液化空氣 (Air Liquide)", "德國默克 (Merck KGaA)", "杜邦 (DuPont)", "Photronics",
    ]),
    ("5. HBM記憶體/封測/光通訊", [
        "SK海力士 (SK hynix)", "Micron（美光）", "日月光投控（ASE）", "Amkor（艾克爾）",
        "康寧 (Corning)", "Coherent", "Fabrinet", "維諦技術 (Vertiv)",
        "安費諾 (Amphenol)", "台達電 (Delta Elec)",
    ]),
    ("6. 台灣台積電核心供應鏈", [
        "漢唐 (UIS)", "帆宣 (Marketech)", "崇越 (Topco Sci)", "辛耘 (Scientech)",
        "中砂 (Kinik)", "華立 (Wah Lee)", "致茂 (Chroma ATE)", "穎崴 (WinWay)",
        "京元電子 (KYEC)", "欣興 (Unimicron)", "南電 (Nan Ya PCB)",
        "鴻海 (Hon Hai)", "廣達 (Quanta)", "緯穎 (Wiwynn)", "緯創 (Wistron)",
    ]),
    ("7. 晶圓代工同業/IDM指標", [
        "三星", "聯電 (UMC)", "格羅方德 (GlobalFoundries)", "力積電 (Powerchip)",
        "中芯國際 (SMIC)", "華虹半導體 (Hua Hong)", "德州儀器 (Texas Inst)",
        "意法半導體 (STMicro)", "安森美 (ON Semi)", "微晶片科技 (Microchip)",
    ]),
]

COMPANY_ASSETS = [a for _, assets in COMPANY_GROUPS for a in assets]
MACRO_ASSETS = [
    "韓國匯率", "VanEck", "SOXX（費半 ETF）",
    "美元兌新台幣匯率（USD/TWD）", "美元兌日圓匯率（USD/JPY）",
    "VIX 恐慌指數", "費城半導體指數（SOX）",
]
TRACKED_ASSETS = ["TSMC", *COMPANY_ASSETS, *MACRO_ASSETS]
FACTOR_COUNT = 33  # 前 33 維為精煉核心波動因子（Tier 1），後 100 維為個股單日震幅（Tier 2）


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
    fwd_log_vol: float | None
    fwd_range_pct: float | None
    all_five_known: bool
    is_pure_future: bool = False
    display_start_date: str | None = None


# =============================================================================
# 1. 資料載入與嚴格 <= T-1 特徵工程
# =============================================================================
def resolve_data_paths() -> tuple[Path, Path]:
    for d in DATA_CANDIDATE_DIRS:
        tr, te = d / TRAIN_FILENAME, d / TEST_FILENAME
        if tr.exists() and te.exists():
            return tr, te
    raise FileNotFoundError(f"找不到 {TRAIN_FILENAME} 與 {TEST_FILENAME}。")


def next_business_days(start_iso: str, count: int) -> list[str]:
    dt = date.fromisoformat(start_iso)
    out: list[str] = []
    while len(out) < count:
        dt += timedelta(days=1)
        if dt.weekday() < 5:
            out.append(dt.isoformat())
    return out


def ewma_vol(ret_arr: np.ndarray, lam: float) -> np.ndarray:
    out = np.empty(len(ret_arr), dtype=np.float64)
    v = 0.0004
    for i, val in enumerate(ret_arr):
        x = val if np.isfinite(val) else 0.0
        v = lam * v + (1.0 - lam) * x * x
        out[i] = max(VOL_FLOOR, np.sqrt(v))
    return out


def gjr_vol(ret_arr: np.ndarray, lam: float = 0.92, leverage: float = 0.48) -> np.ndarray:
    out = np.empty(len(ret_arr), dtype=np.float64)
    v = 0.0004
    for i, val in enumerate(ret_arr):
        x = val if np.isfinite(val) else 0.0
        v = lam * v + (1.0 - lam) * ((1.0 + leverage) if x < 0.0 else 1.0) * x * x
        out[i] = max(VOL_FLOOR, np.sqrt(v))
    return out


def ewma_mean(val_arr: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty(len(val_arr), dtype=np.float64)
    m = 0.015
    for i, val in enumerate(val_arr):
        x = val if np.isfinite(val) else m
        m = alpha * x + (1.0 - alpha) * m
        out[i] = max(VOL_FLOOR, m)
    return out


def load_dataset():
    tr_path, te_path = resolve_data_paths()
    tr_df = pd.read_csv(tr_path, encoding="utf-8-sig")
    te_df = pd.read_csv(te_path, encoding="utf-8-sig")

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

    tsmc_idx = wide_raw["TSMC"].dropna().index
    wide_df = wide_raw.ffill().loc[tsmc_idx].copy()
    wide_df["TSMC"] = wide_raw.loc[tsmc_idx, "TSMC"]

    dates = wide_df.index.to_numpy(dtype=str)
    tsmc_close = wide_df["TSMC"].to_numpy(dtype=np.float64)
    n = len(wide_df)

    # 安全單日對數報酬（濾除 OTC 錯誤跳價 |r| > 0.6，合法值截斷於 [-0.25, 0.25]）
    raw_lr = np.log(wide_df / wide_df.shift(1))
    safe_lr = raw_lr.where(raw_lr.abs() <= 0.6).clip(-0.25, 0.25)
    tsmc_ret = np.full(n, np.nan, dtype=np.float64)
    tsmc_ret[1:] = np.log(tsmc_close[1:] / tsmc_close[:-1])

    comp_lr = safe_lr[COMPANY_ASSETS].to_numpy(dtype=np.float64)
    valid_cnt = np.sum(np.isfinite(comp_lr), axis=1)
    cs_std = np.full(n, np.nan)
    cs_abs = np.full(n, np.nan)
    cs_br = np.full(n, np.nan)
    m10 = valid_cnt >= 10
    cs_std[m10] = np.maximum(VOL_FLOOR, np.nanstd(comp_lr[m10], axis=1))
    cs_abs[m10] = np.maximum(VOL_FLOOR, np.nanmean(np.abs(comp_lr[m10]), axis=1))
    cs_br[m10] = np.nansum(comp_lr[m10] > 0.0, axis=1) / valid_cnt[m10]

    ew82, ew92, ew97, ew252 = ewma_vol(tsmc_ret, 0.82), ewma_vol(tsmc_ret, 0.92), ewma_vol(tsmc_ret, 0.97), ewma_vol(tsmc_ret, 0.992)
    gjr92 = gjr_vol(tsmc_ret, 0.92, 0.48)
    sox_ew90 = ewma_vol(safe_lr["費城半導體指數（SOX）"].to_numpy(dtype=np.float64), 0.90)
    cs_ew90 = ewma_mean(cs_std, 0.12)
    grp_ew90 = [ewma_vol(safe_lr[assets].mean(axis=1).to_numpy(dtype=np.float64), 0.90) for _, assets in COMPANY_GROUPS]

    ret_s, prc_s = pd.Series(tsmc_ret), pd.Series(tsmc_close)
    vol5 = ret_s.rolling(5, min_periods=3).std(ddof=0).clip(lower=VOL_FLOOR).to_numpy()
    vol20 = ret_s.rolling(20, min_periods=3).std(ddof=0).clip(lower=VOL_FLOOR).to_numpy()
    vol60 = ret_s.rolling(60, min_periods=3).std(ddof=0).clip(lower=VOL_FLOOR).to_numpy()
    max5, min5 = prc_s.rolling(5).max().to_numpy(), prc_s.rolling(5).min().to_numpy()
    ma20, std20 = prc_s.rolling(20).mean().to_numpy(), prc_s.rolling(20).std(ddof=0).to_numpy()
    diff_s = prc_s.diff()
    g14 = diff_s.clip(lower=0.0).rolling(14).sum().to_numpy()
    l14 = (-diff_s.clip(upper=0.0)).rolling(14).sum().to_numpy()
    rsi14 = np.where((g14 == 0) & (l14 == 0), 50.0, np.where(l14 == 0, 100.0, 100.0 - 100.0 / (1.0 + g14 / np.where(l14 == 0, 1.0, l14))))

    vix_s = wide_df["VIX 恐慌指數"].clip(lower=5.0)
    vix = vix_s.to_numpy()
    vix_ma5, vix_ma20 = vix_s.rolling(5, min_periods=1).mean().to_numpy(), vix_s.rolling(20, min_periods=1).mean().to_numpy()
    abs_soxx, abs_smh = safe_lr["SOXX（費半 ETF）"].abs().to_numpy(), safe_lr["VanEck"].abs().to_numpy()
    abs_twd = safe_lr["美元兌新台幣匯率（USD/TWD）"].abs().to_numpy()
    abs_jpy = safe_lr["美元兌日圓匯率（USD/JPY）"].abs().to_numpy()
    abs_krw = safe_lr["韓國匯率"].abs().to_numpy()
    abs_comp = np.abs(comp_lr)
    total_p = FACTOR_COUNT + len(COMPANY_ASSETS)

    def extract(a: int):
        if a < 60 or not (np.isfinite(vol5[a]) and np.isfinite(vol20[a]) and np.isfinite(vol60[a])):
            return None
        anc, p1 = ew92[a], tsmc_close[a]
        r1, r5 = tsmc_ret[a], np.log(p1 / tsmc_close[a - 5])
        f = np.full(total_p, np.nan, dtype=np.float64)
        f[0:13] = [
            np.log(ew82[a] / anc), np.log(ew97[a] / anc), np.log(gjr92[a] / anc),
            np.log(vol5[a] / anc), np.log(vol20[a] / anc), np.log(vol60[a] / anc),
            np.log(max(0.002, abs(r1)) / anc), max(0.0, -r1) / anc, max(0.0, -r5) / (anc * np.sqrt(5.0)),
            ((max5[a] - min5[a]) / p1) / (anc * np.sqrt(5.0)),
            ((4.0 * std20[a]) / ma20[a]) / (anc * 4.0) if ma20[a] > 0 else 0.0,
            np.log(anc / ew252[a]), rsi14[a] / 100.0,
        ]
        vd = vix[a] / (100.0 * SQRT_252) if np.isfinite(vix[a]) else np.nan
        v5d = vix_ma5[a] / (100.0 * SQRT_252) if np.isfinite(vix_ma5[a]) else np.nan
        f[13:22] = [
            np.log(vd / anc) if np.isfinite(vd) else np.nan,
            np.log(v5d / anc) if np.isfinite(v5d) else np.nan,
            np.log(vix[a] / vix_ma20[a]) if (np.isfinite(vix[a]) and np.isfinite(vix_ma20[a])) else np.nan,
            np.log(sox_ew90[a] / anc),
            abs_soxx[a] / anc if np.isfinite(abs_soxx[a]) else np.nan,
            abs_smh[a] / anc if np.isfinite(abs_smh[a]) else np.nan,
            abs_twd[a], abs_jpy[a], abs_krw[a],
        ]
        f[22:26] = [
            np.log(cs_ew90[a] / anc),
            np.log(cs_std[a] / anc) if np.isfinite(cs_std[a]) else np.nan,
            np.log(cs_abs[a] / anc) if np.isfinite(cs_abs[a]) else np.nan,
            cs_br[a],
        ]
        for g_i in range(len(COMPANY_GROUPS)):
            f[26 + g_i] = np.log(grp_ew90[g_i][a] / anc)
        f[FACTOR_COUNT:] = abs_comp[a] / anc
        return f, float(anc), float(vol20[a])

    train_samples, test_samples, test_all_starts = [], [], []
    for s_idx in range(61, n):
        ext = extract(s_idx - 1)
        if ext is None:
            continue
        feats, anc_vol, v20 = ext
        s_dt = dates[s_idx]
        is_tr, is_te = s_dt in train_dates, s_dt in test_dates
        if not (is_tr or is_te):
            continue
        anc_dt, anc_close = dates[s_idx - 1], float(tsmc_close[s_idx - 1])
        h_dates, act_cl, step_r, cum_r = [], [], [], []
        all_tr, all_known, last_dt = True, True, anc_dt
        for h in range(HORIZON_DAYS):
            k = s_idx + h
            if k < n:
                dt, c, pc = dates[k], float(tsmc_close[k]), float(tsmc_close[k - 1])
                h_dates.append(dt); act_cl.append(c)
                step_r.append(float(np.log(c / pc))); cum_r.append(float(np.log(c / anc_close)))
                last_dt = dt
                if dt not in train_dates:
                    all_tr = False
            else:
                all_known = all_tr = False
                for fd in next_business_days(last_dt, HORIZON_DAYS - h):
                    h_dates.append(fd); act_cl.append(None); step_r.append(None); cum_r.append(None)
                break
        fwd_lv = float(np.log(max(VOL_FLOOR, np.sqrt(np.mean(np.square(step_r)))))) if all_known else None
        fwd_rng = float((max(act_cl) - min(act_cl)) / anc_close) if all_known else None
        smp = Sample(s_idx, s_dt, anc_dt, anc_close, anc_vol, v20, feats, h_dates, act_cl, cum_r, fwd_lv, fwd_rng, all_known)
        if is_tr and all_tr and all_known:
            train_samples.append(smp)
        elif is_te:
            if all_known:
                test_samples.append(smp)
            test_all_starts.append(smp)

    # 純未來 5 日
    last_ext = extract(n - 1)
    if last_ext is not None:
        feats, anc_vol, v20 = last_ext
        fut_dates = next_business_days(dates[n - 1], HORIZON_DAYS)
        test_all_starts.append(
            Sample(n, FUTURE_KEY, dates[n - 1], float(tsmc_close[n - 1]), anc_vol, v20, feats,
                   fut_dates, [None] * 5, [None] * 5, None, None, False, True, fut_dates[0])
        )
    return wide_df, train_samples, test_samples, test_all_starts


def fit_standardizer(samples: list[Sample]):
    X = np.vstack([s.features for s in samples])
    mu = np.zeros(X.shape[1])
    sd = np.ones(X.shape[1])
    active = np.zeros(X.shape[1], dtype=bool)
    for j in range(X.shape[1]):
        col = X[:, j]
        col = col[np.isfinite(col)]
        if len(col) >= 20:
            s_val = float(np.std(col, ddof=0))
            if s_val >= 1e-10:
                mu[j], sd[j], active[j] = float(np.mean(col)), s_val, True
    return mu, sd, active


def transform_standard(samples: list[Sample], mu: np.ndarray, sd: np.ndarray, active: np.ndarray) -> np.ndarray:
    X = np.vstack([s.features for s in samples])
    Z = np.zeros_like(X)
    for j in range(X.shape[1]):
        if active[j]:
            m = np.isfinite(X[:, j])
            Z[m, j] = np.clip((X[m, j] - mu[j]) / sd[j], -5.0, 5.0)
    return Z


# =============================================================================
# 2. 引擎 1：分層 Huber-Ridge 線性回歸
# =============================================================================
class HierarchicalHuberRidge:
    def fit(self, Z: np.ndarray, y: np.ndarray) -> "HierarchicalHuberRidge":
        n, p = Z.shape
        reg_diag = np.zeros(p + 1)
        reg_diag[1 : FACTOR_COUNT + 1] = 450.0   # 33 維核心波動因子
        reg_diag[FACTOR_COUNT + 1 :] = 6000.0    # 100 維個股強力收縮
        base_w = np.exp(-0.55 * (1.0 - np.arange(n) / max(1, n - 1)))
        w = base_w.copy()
        Xa = np.hstack([np.ones((n, 1)), Z])
        reg_mat = np.diag(reg_diag)
        for _ in range(8):
            Xw = Xa * w[:, None]
            coef = np.linalg.solve(Xw.T @ Xa + reg_mat, Xw.T @ y)
            res = np.abs(y - Xa @ coef)
            w = base_w * np.where(res <= 0.65, 1.0, 0.65 / (res + 1e-12))
        self.coef_ = coef
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        return np.clip(self.coef_[0] + Z @ self.coef_[1:], -0.9, 0.9)


# =============================================================================
# 3. 引擎 2：8-bin 直方圖 Huber GBDT 決策樹（55 棵淺層樹）
# =============================================================================
class HistogramHuberGBDT:
    def __init__(self, n_trees: int = 55, lr: float = 0.04, max_depth: int = 3, min_leaf: int = 85):
        self.n_trees, self.lr, self.max_depth, self.min_leaf = n_trees, lr, max_depth, min_leaf

    def fit(self, Z: np.ndarray, y: np.ndarray) -> "HistogramHuberGBDT":
        n, p = Z.shape
        edges = np.array([np.quantile(Z[:, j], [(b + 1) / 8 for b in range(7)]) for j in range(p)])
        bins = np.column_stack([np.searchsorted(edges[j], Z[:, j], side="right") for j in range(p)])
        self.init_pred_ = float(np.mean(y))
        preds = np.full(n, self.init_pred_)
        rng = np.random.default_rng(77)
        k_sub = max(8, int(p * 0.65))
        all_idxs = np.arange(n, dtype=np.int32)

        def build(idxs: np.ndarray, depth: int, cands: np.ndarray, grad: np.ndarray) -> dict:
            tot_n, tot_g = len(idxs), float(np.sum(grad[idxs]))
            val = tot_g / (tot_n + 60.0)
            if depth >= self.max_depth or tot_n < 2 * self.min_leaf:
                return {"leaf": True, "val": val}
            base = (tot_g * tot_g) / (tot_n + 60.0)
            best_gain, best_f, best_t = 1e-6, -1, 0.0
            gs = grad[idxs]
            for j in cands:
                bs = bins[idxs, j]
                ch = np.bincount(bs, minlength=8)
                sh = np.bincount(bs, weights=gs, minlength=8)
                nl, gl = 0, 0.0
                for b in range(7):
                    nl += int(ch[b]); gl += float(sh[b]); nr = tot_n - nl
                    if nl < self.min_leaf or nr < self.min_leaf:
                        continue
                    gr = tot_g - gl
                    gain = (gl * gl) / (nl + 60.0) + (gr * gr) / (nr + 60.0) - base
                    if gain > best_gain:
                        best_gain, best_f, best_t = gain, int(j), float(edges[j, b])
            if best_f == -1:
                return {"leaf": True, "val": val}
            lm = Z[idxs, best_f] <= best_t
            li, ri = idxs[lm], idxs[~lm]
            if len(li) < self.min_leaf or len(ri) < self.min_leaf:
                return {"leaf": True, "val": val}
            return {"leaf": False, "f": best_f, "t": best_t,
                    "l": build(li, depth + 1, cands, grad), "r": build(ri, depth + 1, cands, grad)}

        self.trees_ = []
        for _ in range(self.n_trees):
            grad = np.clip(y - preds, -0.65, 0.65)
            tree = build(all_idxs, 0, rng.choice(p, size=k_sub, replace=False), grad)
            self.trees_.append(tree)
            preds += self.lr * self._eval_tree(Z, tree)
        return self

    @staticmethod
    def _eval_tree(Z: np.ndarray, root: dict) -> np.ndarray:
        out = np.empty(len(Z))
        def walk(node: dict, idxs: np.ndarray):
            if node["leaf"] or len(idxs) == 0:
                out[idxs] = node["val"]; return
            m = Z[idxs, node["f"]] <= node["t"]
            walk(node["l"], idxs[m]); walk(node["r"], idxs[~m])
        walk(root, np.arange(len(Z), dtype=np.int32))
        return out

    def predict(self, Z: np.ndarray) -> np.ndarray:
        acc = np.full(len(Z), self.init_pred_)
        for t in self.trees_:
            acc += self.lr * self._eval_tree(Z, t)
        return np.clip(acc, -0.9, 0.9)


# =============================================================================
# 4. 引擎 3：三種子殘差 Huber 神經網路（24 -> 12 ELU + 線性捷徑）
# =============================================================================
def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)


def _elu_d(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, 1.0, np.exp(np.clip(x, -20.0, 0.0)))


class ResidualHuberNN:
    def __init__(self, seeds: tuple[int, ...] = (101, 211, 307)):
        self.seeds = seeds

    def fit(self, Z_tr: np.ndarray, y_tr: np.ndarray, Z_va=None, y_va=None, epochs: int = 25) -> "ResidualHuberNN":
        self.y_mean_ = float(np.mean(y_tr))
        yc_tr = y_tr - self.y_mean_
        yc_va = (y_va - self.y_mean_) if y_va is not None else None
        n, p = Z_tr.shape
        self.models_, eps = [], []

        for sd in self.seeds:
            rng = np.random.default_rng(sd)
            W1 = rng.uniform(-np.sqrt(6 / (p + 24)), np.sqrt(6 / (p + 24)), (p, 24)); b1 = np.zeros(24)
            W2 = rng.uniform(-np.sqrt(6 / 36), np.sqrt(6 / 36), (24, 12)); b2 = np.zeros(12)
            W3 = rng.uniform(-np.sqrt(6 / 13), np.sqrt(6 / 13), (12, 1)); b3 = np.zeros(1)
            Ws = rng.uniform(-np.sqrt(6 / (p + 1)), np.sqrt(6 / (p + 1)), (p, 1))
            params = [W1, b1, W2, b2, W3, b3, Ws]
            m, v = [np.zeros_like(a) for a in params], [np.zeros_like(a) for a in params]
            step, best_loss, best_p, best_ep, stale = 0, float("inf"), None, 1, 0

            for ep in range(1, epochs + 1):
                order = rng.permutation(n)
                for s in range(0, n, 128):
                    idx = order[s : s + 128]
                    xb, yb, bs = Z_tr[idx], yc_tr[idx, None], len(idx)
                    z1 = xb @ W1 + b1; a1 = _elu(z1)
                    mask = (rng.random(a1.shape) >= 0.25) / 0.75
                    a1d = a1 * mask
                    z2 = a1d @ W2 + b2; a2 = _elu(z2)
                    pred = a2 @ W3 + b3 + xb @ Ws  # 深度路徑 + 線性捷徑
                    d_out = np.clip(pred - yb, -0.65, 0.65) / bs

                    gW3 = a2.T @ d_out + 0.03 * W3; gb3 = d_out.sum(axis=0)
                    gWs = xb.T @ d_out + 0.10 * Ws
                    dz2 = (d_out @ W3.T) * _elu_d(z2)
                    gW2 = a1d.T @ dz2 + 0.07 * W2; gb2 = dz2.sum(axis=0)
                    dz1 = ((dz2 @ W2.T) * mask) * _elu_d(z1)
                    gW1 = xb.T @ dz1 + 0.07 * W1; gb1 = dz1.sum(axis=0)

                    step += 1
                    for k, g in enumerate([gW1, gb1, gW2, gb2, gW3, gb3, gWs]):
                        m[k] = 0.9 * m[k] + 0.1 * g
                        v[k] = 0.999 * v[k] + 0.001 * (g * g)
                        params[k] -= 0.0018 * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)

                if Z_va is not None and yc_va is not None:
                    pv = (_elu(_elu(Z_va @ W1 + b1) @ W2 + b2) @ W3 + b3 + Z_va @ Ws).ravel()
                    ae = np.abs(pv - yc_va)
                    vl = float(np.mean(np.where(ae <= 0.65, 0.5 * ae ** 2, 0.65 * (ae - 0.325))))
                    if vl < best_loss:
                        best_loss, best_ep, stale, best_p = vl, ep, 0, [a.copy() for a in params]
                    else:
                        stale += 1
                        if stale >= 6:
                            break
            self.models_.append(best_p if best_p is not None else [a.copy() for a in params])
            eps.append(best_ep)
        self.best_epoch_ = max(6, int(round(float(np.mean(eps)))))
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        acc = np.zeros(len(Z))
        for W1, b1, W2, b2, W3, b3, Ws in self.models_:
            acc += (_elu(_elu(Z @ W1 + b1) @ W2 + b2) @ W3 + b3 + Z @ Ws).ravel() + self.y_mean_
        return np.clip(acc / len(self.models_), -0.9, 0.9)


# =============================================================================
# 5. 整合配權、共形校準、因果 Online ACI 與準確率評分
# =============================================================================
def select_weights(val_samples: list[Sample], p_r: np.ndarray, p_g: np.ndarray, p_n: np.ndarray) -> dict[str, float]:
    anc = np.array([s.anchor_vol for s in val_samples])
    y_true = np.array([s.fwd_log_vol - np.log(s.anchor_vol) for s in val_samples])
    cum = np.array([[s.cum_returns[h] for h in range(HORIZON_DAYS)] for s in val_samples])
    best_obj, best_w = float("inf"), {"ridge": 0.35, "gbdt": 0.30, "nn": 0.35}
    for wr_i in range(11):
        wr = wr_i / 10.0
        for wg_i in range(11 - wr_i):
            wg = wg_i / 10.0
            wn = (10 - wr_i - wg_i) / 10.0
            pred = wr * p_r + wg * p_g + wn * p_n
            mse = float(np.mean((y_true - pred) ** 2))
            pv = np.exp(np.clip(np.log(anc) + pred, -6.0, -1.2))
            wk = 0.0
            for h in range(HORIZON_DAYS):
                sr = cum[:, h] / pv
                lo, hi = float(np.quantile(sr, 0.10)) * pv, float(np.quantile(sr, 0.90)) * pv
                yt = cum[:, h]
                wk += float(np.mean((hi - lo) + np.where(yt < lo, lo - yt, np.where(yt > hi, yt - hi, 0.0)) * 10.0))
            obj = (wk / HORIZON_DAYS) + 0.25 * mse + 0.008 * ((wr - 0.35) ** 2 + (wg - 0.30) ** 2 + (wn - 0.35) ** 2)
            if obj < best_obj:
                best_obj, best_w = obj, {"ridge": wr, "gbdt": wg, "nn": wn}
    return best_w


def calibrate_bands(val_samples: list[Sample], pv: np.ndarray):
    bands = []
    for h in range(HORIZON_DAYS):
        sr = np.array([s.cum_returns[h] for s in val_samples]) / pv
        bands.append({q: float(np.quantile(sr, q)) for q in (0.10, 0.25, 0.50, 0.75, 0.90)})
    mult = float(np.quantile(np.array([s.fwd_range_pct for s in val_samples]) / pv, 0.50))
    return bands, mult


def causal_aci_scales(samples: list[Sample], pv: np.ndarray, bands: list[dict], eta: float = 0.015) -> np.ndarray:
    n = len(samples)
    scales = np.ones((HORIZON_DAYS, n))
    for h in range(HORIZON_DAYS):
        q10, q90 = bands[h][0.10], bands[h][0.90]
        sc = 1.0
        hits = np.zeros(n, dtype=np.int8)
        for i in range(n):
            lag = i - (h + 1)
            if lag >= 0 and samples[lag].actual_closes[h] is not None and eta > 0:
                sc = float(np.clip(sc * np.exp(eta * ((0.0 if hits[lag] else 1.0) - 0.20)), 0.74, 1.38))
            scales[h, i] = sc
            if samples[i].actual_closes[h] is not None:
                yt = samples[i].cum_returns[h]
                hits[i] = 1 if (q10 * pv[i] * sc <= yt <= q90 * pv[i] * sc) else 0
    return scales


def eval_test_accuracy(samples: list[Sample], pred_lv: np.ndarray, bands: list[dict], mult: float, use_aci: bool = True):
    pv = np.exp(pred_lv)
    scales = causal_aci_scales(samples, pv, bands, 0.015 if use_aci else 0.0)
    y_lv = np.array([s.fwd_log_vol for s in samples])
    y_rng = np.array([s.fwd_range_pct for s in samples])
    vol_r2 = 1.0 - float(np.sum((y_lv - pred_lv) ** 2)) / float(np.sum((y_lv - np.mean(y_lv)) ** 2))
    rng_mae = float(np.mean(np.abs(pv * mult - y_rng))) * 100.0
    c80 = c50 = wk = 0.0
    for h in range(HORIZON_DAYS):
        ev = pv * scales[h]
        yt = np.array([s.cum_returns[h] for s in samples])
        lo80, hi80 = bands[h][0.10] * ev, bands[h][0.90] * ev
        lo50, hi50 = bands[h][0.25] * ev, bands[h][0.75] * ev
        c80 += float(np.mean((yt >= lo80) & (yt <= hi80))) * 100.0
        c50 += float(np.mean((yt >= lo50) & (yt <= hi50))) * 100.0
        wk += float(np.mean((hi80 - lo80) + np.where(yt < lo80, lo80 - yt, np.where(yt > hi80, yt - hi80, 0.0)) * 10.0)) * 100.0
    return {"vol_r2": vol_r2 * 100.0, "range_mae": rng_mae, "cov80": c80 / 5, "cov50": c50 / 5, "winkler": wk / 5}


# =============================================================================
# 6. 輸出「預測區間 vs 實際收盤價」高解析圖表（零額外套件，支援 SVG 與 PNG）
# =============================================================================
def export_forecast_chart(
    sample: Sample,
    days_out: list[dict],
    wide_df: pd.DataFrame,
    day1_bands: dict[str, tuple[float, float]],
    eval_ens: dict,
    weights: dict[str, float],
    out_prefix: Path,
) -> tuple[Path, Path | None]:
    """繪製雙圖表（上：所選日期前後 15 交易日走勢與 80% 包絡帶；下：5 日預測扇形帶 vs 實際股價）。"""
    W, H = 980, 740

    # --- 上圖資料：所選日期前後 15 個交易日 ---
    all_dates = list(wide_df.index)
    c_idx = all_dates.index(sample.start_date) if sample.start_date in all_dates else len(all_dates) - 1
    s_i, e_i = max(0, c_idx - 15), min(len(all_dates) - 1, c_idx + 15)
    tl_dates = all_dates[s_i : e_i + 1]
    tl_close = [float(wide_df.loc[d, "TSMC"]) for d in tl_dates]
    tl_hi = [day1_bands[d][1] if d in day1_bands else None for d in tl_dates]
    tl_lo = [day1_bands[d][0] if d in day1_bands else None for d in tl_dates]

    # --- 下圖資料：T-1 + 未來 5 日 ---
    f_labels = [f"{sample.anchor_date}\n(T-1)", *[f"{d['date']}\n(+{d['day']}日)" for d in days_out]]
    p90 = [sample.anchor_close, *[d["p90"] for d in days_out]]
    p75 = [sample.anchor_close, *[d["p75"] for d in days_out]]
    p50 = [sample.anchor_close, *[d["p50"] for d in days_out]]
    p25 = [sample.anchor_close, *[d["p25"] for d in days_out]]
    p10 = [sample.anchor_close, *[d["p10"] for d in days_out]]
    act = [sample.anchor_close, *[d["actual"] for d in days_out]]

    def map_series(vals, x0, x1, y0, y1, vmin, vmax):
        n_v = len(vals)
        pts = []
        for i, v in enumerate(vals):
            if v is None:
                continue
            x = x0 + (x1 - x0) * (i / max(1, n_v - 1))
            y = y1 - (y1 - y0) * ((v - vmin) / max(1e-9, vmax - vmin))
            pts.append((i, x, y, v))
        return pts

    # 上圖座標框
    tx0, tx1, ty0, ty1 = 76, 936, 130, 325
    t_vals = [v for v in (tl_close + tl_hi + tl_lo) if v is not None]
    tmin, tmax = min(t_vals) * 0.97, max(t_vals) * 1.03
    pts_tc = map_series(tl_close, tx0, tx1, ty0, ty1, tmin, tmax)
    pts_thi = map_series(tl_hi, tx0, tx1, ty0, ty1, tmin, tmax)
    pts_tlo = map_series(tl_lo, tx0, tx1, ty0, ty1, tmin, tmax)

    # 下圖座標框
    fx0, fx1, fy0, fy1 = 76, 936, 425, 650
    f_vals = [v for v in (p90 + p10 + act) if v is not None]
    fmin, fmax = min(f_vals) * 0.97, max(f_vals) * 1.03
    pts_90 = map_series(p90, fx0, fx1, fy0, fy1, fmin, fmax)
    pts_75 = map_series(p75, fx0, fx1, fy0, fy1, fmin, fmax)
    pts_50 = map_series(p50, fx0, fx1, fy0, fy1, fmin, fmax)
    pts_25 = map_series(p25, fx0, fx1, fy0, fy1, fmin, fmax)
    pts_10 = map_series(p10, fx0, fx1, fy0, fy1, fmin, fmax)
    pts_ac = map_series(act, fx0, fx1, fy0, fy1, fmin, fmax)

    def poly_str(pts):
        return " ".join(f"{x:.1f},{y:.1f}" for _, x, y, _ in pts)

    # 計算本次 5 日命中率
    known = [d for d in days_out if d["actual"] is not None]
    hits = sum(1 for d in known if d["p10"] <= d["actual"] <= d["p90"])
    hit_txt = f"{hits}/{len(known)} 天 ({hits/len(known)*100:.0f}%)" if known else "尚未開盤"
    start_disp = sample.display_start_date if sample.is_pure_future else sample.start_date

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text { font-family: "Microsoft JhengHei", "Segoe UI", sans-serif; }</style>',
        # 標題與準確率摘要列
        '<text x="36" y="42" font-size="22" font-weight="800" fill="#111827">股票預測 · More accurate without Jenson（Python 版）</text>',
        f'<text x="36" y="66" font-size="12.5" fill="#4b5563">資訊截止日（T-1）：{sample.anchor_date}（收盤 {sample.anchor_close:.2f}） → 預估 {start_disp} 起 5 個交易日起伏範圍</text>',
        f'<rect x="36" y="78" width="908" height="32" rx="8" fill="#f8fafc" stroke="#e5e7eb"/>',
        f'<text x="50" y="99" font-size="12" font-weight="700" fill="#0f766e">20% 測試集 80% 涵蓋率：{eval_ens["cov80"]:.1f}% ｜ 本次 5 日命中：{hit_txt} ｜ Winkler 評分：{eval_ens["winkler"]:.2f}% ｜ 權重：線性回歸 {weights["ridge"]*100:.0f}% / 決策樹 {weights["gbdt"]*100:.0f}% / 神經網路 {weights["nn"]*100:.0f}%</text>',
        # 上圖框線與格線
        f'<text x="{tx0}" y="124" font-size="12" font-weight="700" fill="#111827">① 時間軸聚焦（所選日期前 15 天 ～ 後 15 天：{tl_dates[0]} ～ {tl_dates[-1]}）</text>',
    ]
    for g in range(5):
        gy = ty0 + (ty1 - ty0) * g / 4
        gv = tmax - (tmax - tmin) * g / 4
        svg.append(f'<line x1="{tx0}" y1="{gy:.1f}" x2="{tx1}" y2="{gy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{tx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#6b7280">{gv:.0f}</text>')
    if len(pts_thi) >= 2 and len(pts_tlo) >= 2:
        env_poly = poly_str(pts_thi) + " " + poly_str(list(reversed(pts_tlo)))
        svg.append(f'<polygon points="{env_poly}" fill="rgba(15,118,110,0.10)"/>')
        svg.append(f'<polyline points="{poly_str(pts_thi)}" fill="none" stroke="#059669" stroke-width="1.3"/>')
        svg.append(f'<polyline points="{poly_str(pts_tlo)}" fill="none" stroke="#e11d48" stroke-width="1.3"/>')
    svg.append(f'<polyline points="{poly_str(pts_tc)}" fill="none" stroke="#111827" stroke-width="2.2"/>')
    step_x = max(1, len(tl_dates) // 5)
    for i, x, y, _ in pts_tc:
        is_sel = tl_dates[i] == sample.start_date
        r = 6 if is_sel else 2.8
        fill = "#d97706" if is_sel else "#111827"
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"/>')
        if (i % step_x == 0 and (len(tl_dates) - 1 - i) >= max(2, step_x // 2)) or i == len(tl_dates) - 1:
            svg.append(f'<text x="{x:.1f}" y="{ty1 + 18}" text-anchor="middle" font-size="10" fill="#6b7280">{tl_dates[i]}</text>')

    # 下圖：5 日扇形預測 vs 實際收盤價
    svg.append(f'<text x="{fx0}" y="395" font-size="12" font-weight="700" fill="#111827">② 未來 5 日預估起伏範圍（80% 外帶 P10～P90、50% 核心帶 P25～P75）vs 真實收盤價</text>')
    for g in range(5):
        gy = fy0 + (fy1 - fy0) * g / 4
        gv = fmax - (fmax - fmin) * g / 4
        svg.append(f'<line x1="{fx0}" y1="{gy:.1f}" x2="{fx1}" y2="{gy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{fx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#6b7280">{gv:.0f}</text>')

    svg.append(f'<polygon points="{poly_str(pts_90)} {poly_str(list(reversed(pts_10)))}" fill="rgba(15,118,110,0.09)"/>')
    svg.append(f'<polygon points="{poly_str(pts_75)} {poly_str(list(reversed(pts_25)))}" fill="rgba(15,118,110,0.17)"/>')
    svg.append(f'<polyline points="{poly_str(pts_90)}" fill="none" stroke="#059669" stroke-width="2" stroke-dasharray="5,4"/>')
    svg.append(f'<polyline points="{poly_str(pts_50)}" fill="none" stroke="#0f766e" stroke-width="1.6" stroke-dasharray="3,3"/>')
    svg.append(f'<polyline points="{poly_str(pts_10)}" fill="none" stroke="#e11d48" stroke-width="2" stroke-dasharray="5,4"/>')
    svg.append(f'<polyline points="{poly_str(pts_ac)}" fill="none" stroke="#111827" stroke-width="2.8"/>')

    for i, x, y, v in pts_90:
        if i > 0:
            svg.append(f'<text x="{x:.1f}" y="{y - 7:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#059669">{v:.1f}</text>')
    for i, x, y, v in pts_10:
        if i > 0:
            svg.append(f'<text x="{x:.1f}" y="{y + 14:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#e11d48">{v:.1f}</text>')
    for i, x, y, v in pts_ac:
        fill = "#d97706" if i == 0 else "#111827"
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.2" fill="{fill}"/>')
        tx = x + 16 if i == 0 else x
        below_p10 = (i > 0 and v < p10[i])
        ty = y + 16 if below_p10 else y - 10
        svg.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="10.5" font-weight="800" fill="{fill}">{v:.1f}</text>')

    for i, lbl in enumerate(f_labels):
        x = fx0 + (fx1 - fx0) * (i / 5.0)
        parts = lbl.split("\n")
        svg.append(f'<text x="{x:.1f}" y="{fy1 + 18}" text-anchor="middle" font-size="10.5" fill="#374151">{html.escape(parts[0])}</text>')
        svg.append(f'<text x="{x:.1f}" y="{fy1 + 33}" text-anchor="middle" font-size="10" fill="#6b7280">{html.escape(parts[1])}</text>')

    # 圖例
    svg.append(
        '<g transform="translate(76, 706)" font-size="11" fill="#374151">'
        '<line x1="0" y1="0" x2="22" y2="0" stroke="#111827" stroke-width="2.8"/><text x="28" y="4">真實收盤價</text>'
        '<line x1="115" y1="0" x2="137" y2="0" stroke="#059669" stroke-width="2" stroke-dasharray="5,4"/><text x="143" y="4">80% 上限 (P90)</text>'
        '<rect x="255" y="-6" width="18" height="12" fill="rgba(15,118,110,0.22)"/><text x="279" y="4">50% 核心區間 (P25～P75)</text>'
        '<line x1="440" y1="0" x2="462" y2="0" stroke="#0f766e" stroke-width="1.6" stroke-dasharray="3,3"/><text x="468" y="4">中位參考 (P50)</text>'
        '<line x1="575" y1="0" x2="597" y2="0" stroke="#e11d48" stroke-width="2" stroke-dasharray="5,4"/><text x="603" y="4">80% 下限 (P10)</text>'
        '<circle cx="725" cy="0" r="5" fill="#d97706"/><text x="736" y="4">起始 / T-1 基準點</text>'
        '</g>'
    )
    svg.append("</svg>")

    svg_path = out_prefix.with_suffix(".svg")
    svg_path.write_text("\n".join(svg), encoding="utf-8")

    # 若系統有 Chrome 或 Edge，自動再轉存一張高解析 PNG 方便直接貼入報告
    png_path: Path | None = None
    for browser in [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]:
        if browser.exists():
            candidate = out_prefix.with_suffix(".png")
            try:
                subprocess.run(
                    [
                        str(browser), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--force-device-scale-factor=2", f"--window-size={W},{H}",
                        f"--screenshot={candidate}", svg_path.resolve().as_uri(),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                png_path = candidate
                break
            except Exception:
                pass
    return svg_path, png_path


# =============================================================================
# 7. 主程式：訓練三引擎 → 輸入日期 → 輸出準確率與圖表
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="台積電三引擎預測系統（單一 Python 完整版）")
    parser.add_argument("--date", type=str, default=None, help="指定預估起始日期（如 2026-11-20 或 future）")
    parser.add_argument("--epochs", type=int, default=25, help="神經網路最大訓練輪數（預設 25）")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("[1/3] 載入 80% 訓練集與 20% 測試集（108 檔資產、20 年日線）...")
    wide_df, train_samples, test_samples, test_all_starts = load_dataset()

    print("[2/3] 訓練三引擎：線性回歸（Huber-Ridge）＋ 決策樹（GBDT）＋ 殘差神經網路（NN）...")
    val_start = int(len(train_samples) * 0.85)
    in_tr, val_smps = train_samples[: val_start - 4], train_samples[val_start:]

    mu_in, sd_in, act_in = fit_standardizer(in_tr)
    Z_in, Z_va = transform_standard(in_tr, mu_in, sd_in, act_in), transform_standard(val_smps, mu_in, sd_in, act_in)
    y_in = np.array([s.fwd_log_vol - np.log(s.anchor_vol) for s in in_tr])
    y_va = np.array([s.fwd_log_vol - np.log(s.anchor_vol) for s in val_smps])

    val_r = HierarchicalHuberRidge().fit(Z_in, y_in).predict(Z_va)
    val_g = HistogramHuberGBDT().fit(Z_in[:, :FACTOR_COUNT], y_in).predict(Z_va[:, :FACTOR_COUNT])
    in_nn = ResidualHuberNN().fit(Z_in[:, :FACTOR_COUNT], y_in, Z_va[:, :FACTOR_COUNT], y_va, epochs=args.epochs)
    val_n = in_nn.predict(Z_va[:, :FACTOR_COUNT])

    weights = select_weights(val_smps, val_r, val_g, val_n)
    val_ens = weights["ridge"] * val_r + weights["gbdt"] * val_g + weights["nn"] * val_n
    anc_va = np.array([s.anchor_vol for s in val_smps])
    ens_bands, ens_mult = calibrate_bands(val_smps, np.exp(np.clip(np.log(anc_va) + val_ens, -6.0, -1.2)))
    base_bands, base_mult = calibrate_bands(val_smps, np.array([s.vol20 for s in val_smps]))

    # 完整 80% 訓練集重訓三引擎
    mu_f, sd_f, act_f = fit_standardizer(train_samples)
    Z_tr_f = transform_standard(train_samples, mu_f, sd_f, act_f)
    Z_te_f = transform_standard(test_samples, mu_f, sd_f, act_f)
    Z_all_f = transform_standard(test_all_starts, mu_f, sd_f, act_f)
    y_tr_f = np.array([s.fwd_log_vol - np.log(s.anchor_vol) for s in train_samples])

    final_r = HierarchicalHuberRidge().fit(Z_tr_f, y_tr_f)
    final_g = HistogramHuberGBDT().fit(Z_tr_f[:, :FACTOR_COUNT], y_tr_f)
    final_n = ResidualHuberNN().fit(Z_tr_f[:, :FACTOR_COUNT], y_tr_f, epochs=in_nn.best_epoch_)

    te_ratio = (
        weights["ridge"] * final_r.predict(Z_te_f)
        + weights["gbdt"] * final_g.predict(Z_te_f[:, :FACTOR_COUNT])
        + weights["nn"] * final_n.predict(Z_te_f[:, :FACTOR_COUNT])
    )
    te_lv = np.clip(np.log(np.array([s.anchor_vol for s in test_samples])) + te_ratio, -6.0, -1.2)
    eval_ens = eval_test_accuracy(test_samples, te_lv, ens_bands, ens_mult, use_aci=True)
    eval_base = eval_test_accuracy(test_samples, np.log(np.array([s.vol20 for s in test_samples])), base_bands, base_mult, use_aci=False)

    # 預計算所有測試起始日（套用嚴格因果 Online ACI）
    all_ratio = (
        weights["ridge"] * final_r.predict(Z_all_f)
        + weights["gbdt"] * final_g.predict(Z_all_f[:, :FACTOR_COUNT])
        + weights["nn"] * final_n.predict(Z_all_f[:, :FACTOR_COUNT])
    )
    all_pv = np.exp(np.clip(np.log(np.array([s.anchor_vol for s in test_all_starts])) + all_ratio, -6.0, -1.2))
    all_scales = causal_aci_scales(test_all_starts, all_pv, ens_bands, eta=0.015)

    forecast_map, day1_bands = {}, {}
    for i, smp in enumerate(test_all_starts):
        days_out = []
        for h in range(HORIZON_DAYS):
            ev = float(all_pv[i] * all_scales[h, i])
            days_out.append({
                "day": h + 1, "date": smp.horizon_dates[h],
                "p10": smp.anchor_close * float(np.exp(ens_bands[h][0.10] * ev)),
                "p25": smp.anchor_close * float(np.exp(ens_bands[h][0.25] * ev)),
                "p50": smp.anchor_close * float(np.exp(ens_bands[h][0.50] * ev)),
                "p75": smp.anchor_close * float(np.exp(ens_bands[h][0.75] * ev)),
                "p90": smp.anchor_close * float(np.exp(ens_bands[h][0.90] * ev)),
                "actual": smp.actual_closes[h],
            })
        forecast_map[smp.start_date] = (smp, days_out, float(all_pv[i]))
        if not smp.is_pure_future:
            day1_bands[smp.start_date] = (days_out[0]["p10"], days_out[0]["p90"])

    print(f"[3/3] 訓練完成（耗時 {time.perf_counter() - t0:.2f} 秒）！")
    w_gain = (eval_base["winkler"] - eval_ens["winkler"]) / eval_base["winkler"] * 100.0
    print("\n================ 20% 獨立測試集準確率報告 ================")
    print(f"自動權重       ：線性回歸 {weights['ridge']*100:.0f}% ／ 決策樹 {weights['gbdt']*100:.0f}% ／ 神經網路 {weights['nn']*100:.0f}%")
    print(f"80% 區間涵蓋率 ：{eval_ens['cov80']:.1f}%（目標 80%）")
    print(f"50% 核心涵蓋率 ：{eval_ens['cov50']:.1f}%（目標 50%）")
    print(f"5 日振幅誤差   ：{eval_ens['range_mae']:.2f}%")
    print(f"Winkler 評分   ：{eval_ens['winkler']:.2f}%（優於靜態基準 -{w_gain:.1f}%）")
    print("==========================================================\n")

    valid_dates = [k for k in forecast_map if k != FUTURE_KEY]
    default_date = test_samples[-1].start_date
    if args.date:
        user_input = args.date.strip()
    else:
        user_input = input(
            f"請輸入要預測的起始日期（測試區間 {valid_dates[0]} ～ {valid_dates[-1]}，輸入 future 預測未來 5 日，直接 Enter 預設 {default_date}）："
        ).strip() or default_date

    key = FUTURE_KEY if user_input.lower() == "future" else user_input
    if key not in forecast_map:
        raise ValueError(f"找不到日期「{user_input}」，請輸入 {valid_dates[0]} ～ {valid_dates[-1]} 之間的台積電交易日（或 future）。")

    smp, days_out, pred_vol = forecast_map[key]
    rows = []
    hits, known = 0, 0
    for d in days_out:
        if d["actual"] is not None:
            known += 1
            ok = d["p10"] <= d["actual"] <= d["p90"]
            hits += int(ok)
            st_str, act_str = ("命中 80% 帶" if ok else "超出區間"), f"{d['actual']:.2f}"
        else:
            st_str, act_str = "尚未開盤", "--"
        rows.append({
            "天數": f"+{d['day']} 日", "日期": d["date"],
            "P10 下限": round(d["p10"], 2), "P50 中位": round(d["p50"], 2), "P90 上限": round(d["p90"], 2),
            "真實收盤": act_str, "狀態": st_str,
        })

    print(f"\n>>> 資訊截止日（T-1）：{smp.anchor_date}（收盤 {smp.anchor_close:.2f}）｜預估日波動：{pred_vol*100:.2f}% / 日")
    print(pd.DataFrame(rows).to_string(index=False))
    if known > 0:
        print(f">>> 本次 5 日區間命中率：{hits} / {known} 天（{hits / known * 100:.0f}%）")

    tag = "future" if key == FUTURE_KEY else key
    out_prefix = BASE_DIR / f"forecast_{tag}"
    svg_path, png_path = export_forecast_chart(smp, days_out, wide_df, day1_bands, eval_ens, weights, out_prefix)
    print(f"\n圖表已輸出：")
    print(f"  - SVG 向量圖：{svg_path}")
    if png_path:
        print(f"  - PNG 高畫質圖：{png_path}")


if __name__ == "__main__":
    main()
