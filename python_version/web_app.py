"""簡約風互動網頁版（Streamlit）：執行 `streamlit run web_app.py` 即可啟動。"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import FUTURE_OPTION_VALUE
from pipeline import PipelineResult, run_full_pipeline

st.set_page_config(page_title="股票預測 · More accurate without Jenson", layout="wide")

st.markdown(
    """
    <style>
      .stApp { background-color: #f8f9fa; color: #111827; }
      h1 { font-weight: 700 !important; letter-spacing: -0.02em; }
      .subtitle { color: #6b7280; font-size: 14px; margin-top: -10px; margin-bottom: 20px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("股票預測")
st.markdown('<p class="subtitle">More accurate without Jenson · Python 三引擎條件波動與起伏範圍預估</p>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="正在載入 20 年資料並訓練三引擎（線性回歸 ＋ 決策樹 ＋ 三種子殘差神經網路）...")
def get_trained_result(epochs: int) -> PipelineResult:
    return run_full_pipeline(epochs=epochs)


with st.sidebar:
    st.header("控制面板")
    epochs = st.number_input("神經網路最大訓練輪數", min_value=10, max_value=100, value=25, step=5)
    run_btn = st.button("重新訓練模型", type="primary", use_container_width=True)
    if run_btn:
        st.cache_resource.clear()

res = get_trained_result(int(epochs))
bundle = res.bundle
wide_df = bundle.wide_df

# 日期選單（預設為最後一個完整 5 日測試起始日）
test_keys = [k for k in res.forecast_map if k != FUTURE_OPTION_VALUE]
all_options = [*test_keys, FUTURE_OPTION_VALUE]
default_idx = max(0, len(test_keys) - 5)


def format_option(k: str) -> str:
    s = res.forecast_map[k].sample
    if s.is_pure_future:
        return f"{s.display_start_date} 起未來五日（讀取 <= {s.anchor_date}）"
    return f"{k}（讀取 <= {s.anchor_date}）"


col_sel, col_zoom = st.columns([2, 1])
with col_sel:
    selected_key = st.selectbox("預估起始日期（嚴格僅讀取 T-1 前資訊）", all_options, index=default_idx, format_func=format_option)
with col_zoom:
    zoom_mode = st.selectbox("時間軸顯示範圍", ["±15 天（預設聚焦）", "近 3 月", "近 1 年", "20% 測試集", "全部 20 年"], index=0)

fc = res.forecast_map[selected_key]
s = fc.sample

# 1) 完整時間軸（預設自動放大至所選日期前 15 天 ～ 後 15 天）
st.subheader("完整股價時間軸")
dates_list = list(wide_df.index)
max_idx = len(dates_list) - 1
center_idx = dates_list.index(selected_key) if (selected_key in dates_list) else max_idx

if zoom_mode.startswith("±15"):
    s_idx, e_idx = max(0, center_idx - 15), min(max_idx, center_idx + 15)
elif zoom_mode == "近 3 月":
    s_idx, e_idx = max(0, max_idx - 63), max_idx
elif zoom_mode == "近 1 年":
    s_idx, e_idx = max(0, max_idx - 252), max_idx
elif zoom_mode == "20% 測試集":
    s_idx = next((i for i, d in enumerate(dates_list) if d in bundle.test_dates), 0)
    e_idx = max_idx
else:
    s_idx, e_idx = 0, max_idx

tl_range = st.slider("手動微調時間軸區間（交易日索引）", 0, max_idx, (s_idx, e_idx))
sub_dates = dates_list[tl_range[0] : tl_range[1] + 1]
tl_df = pd.DataFrame(
    {
        "TSMC 收盤價": [float(wide_df.loc[d, "TSMC"]) for d in sub_dates],
        "80% 起伏上界 (P90)": [res.day1_band_by_date[d][1] if d in res.day1_band_by_date else None for d in sub_dates],
        "80% 起伏下界 (P10)": [res.day1_band_by_date[d][0] if d in res.day1_band_by_date else None for d in sub_dates],
    },
    index=sub_dates,
)
st.caption(f"檢視區間：{sub_dates[0]} ～ {sub_dates[-1]}（共 {len(sub_dates):,} 個交易日）")
st.line_chart(tl_df, color=["#111827", "#059669", "#e11d48"], height=260)

# 2) 5 日起伏範圍與關鍵指標
c_left, c_right = st.columns([2.2, 1])
with c_left:
    start_label = s.display_start_date if s.is_pure_future else s.start_date
    st.subheader(f"5 日起伏範圍（僅讀 <= {s.anchor_date} → 預估 {start_label} 起 5 日）")
    fan_index = [f"{s.anchor_date} (T-1)", *[f"{d.date} (+{d.day})" for d in fc.days]]
    fan_df = pd.DataFrame(
        {
            "80% 上限 (P90)": [s.anchor_close, *[d.p90 for d in fc.days]],
            "50% 核心上 (P75)": [s.anchor_close, *[d.p75 for d in fc.days]],
            "中位參考 (P50)": [s.anchor_close, *[d.p50 for d in fc.days]],
            "50% 核心下 (P25)": [s.anchor_close, *[d.p25 for d in fc.days]],
            "80% 下限 (P10)": [s.anchor_close, *[d.p10 for d in fc.days]],
            "真實收盤價": [s.anchor_close, *[d.actual_close for d in fc.days]],
        },
        index=fan_index,
    )
    st.line_chart(fan_df, color=["#059669", "#14b8a6", "#0f766e", "#14b8a6", "#e11d48", "#111827"], height=330)

with c_right:
    st.subheader("摘要指標")
    d5 = fc.days[-1]
    w = res.weights
    st.metric("資訊截止日（T-1）", f"{s.anchor_close:.2f}", s.anchor_date)
    st.metric("第 5 天 80% 起伏範圍", f"{d5.p10:.1f} ～ {d5.p90:.1f}")
    st.metric("預估日波動率", f"{fc.pred_daily_vol*100:.2f}% / 日", f"5 日振幅約 {fc.pred_swing_pct:.1f}%")
    st.metric("測試集 80% 涵蓋率", f"{res.eval_ens['coverage80']:.1f}%", f"波動 R² {res.eval_ens['vol_r2']*100:+.2f}%")
    st.caption(f"自動權重：線性回歸 {w['ridge']*100:.0f}% ／ 決策樹 {w['gbdt']*100:.0f}% ／ 神經網路 {w['nn']*100:.0f}%")

# 3) 逐日明細表
st.subheader("未來 5 個交易日區間明細")
detail_df = pd.DataFrame([
    {
        "天數": f"+{d.day} 日",
        "日期": d.date,
        "P10 下限": round(d.p10, 2),
        "P25 核心下": round(d.p25, 2),
        "P50 中位": round(d.p50, 2),
        "P75 核心上": round(d.p75, 2),
        "P90 上限": round(d.p90, 2),
        "真實收盤": round(d.actual_close, 2) if d.actual_close is not None else None,
        "80% 帶命中": ("命中" if (d.p10 <= d.actual_close <= d.p90) else "超出") if d.actual_close is not None else "尚未開盤",
    }
    for d in fc.days
])
st.dataframe(detail_df, use_container_width=True, hide_index=True)

# 4) 折疊進階分析（模型比較與前 15 大權重公司）
with st.expander("20% 獨立測試集模型比較與前 15 大權重公司"):
    base_w = res.eval_base["winkler_pct"]
    comp_df = pd.DataFrame([
        {
            "模型": name,
            "波動 R²": f"{ev['vol_r2']*100:+.2f}%",
            "5 日振幅誤差": f"{ev['range_mae_pct']:.2f}%",
            "80% 涵蓋率": f"{ev['coverage80']:.1f}%",
            "Winkler 綜合評分": f"{ev['winkler_pct']:.2f}% ({(ev['winkler_pct']-base_w)/base_w*100:+.1f}%)",
        }
        for name, ev in [
            ("三引擎整合 ＋ 因果 ACI", res.eval_ens),
            ("分層 Huber-Ridge", res.eval_ridge),
            ("8-bin 直方圖 GBDT", res.eval_gbdt),
            ("三種子殘差神經網路", res.eval_nn),
            ("靜態 Vol20 基準", res.eval_base),
        ]
    ])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("**分層線性回歸：權重最高前 15 家公司**")
    top_df = pd.DataFrame([
        {"排名": i + 1, "公司名稱": r["company"], "產業族群": r["group"], "權重": round(r["weight"], 5), "權重強度": round(r["abs_weight"], 5)}
        for i, r in enumerate(res.top_companies)
    ])
    st.dataframe(top_df, use_container_width=True, hide_index=True)
