"""命令列執行入口：訓練三引擎、顯示 20% 測試集成績、前 15 大權重公司與指定日期 5 日起伏預估。"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import pandas as pd

from config import FUTURE_OPTION_VALUE
from pipeline import run_full_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="股票預測 · More accurate without Jenson (Python 版)")
    parser.add_argument("--date", type=str, default=None, help="指定測試期預估起始日（例如 2026-11-20，或輸入 future 預估最新未來 5 日）")
    parser.add_argument("--epochs", type=int, default=25, help="神經網路最大訓練輪數（預設 25）")
    parser.add_argument("--save-csv", type=str, default=None, help="選擇性將所選日期的 5 日預估區間輸出為 CSV")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("正在載入 80% 訓練集與 20% 測試集並訓練三引擎模型...")
    res = run_full_pipeline(epochs=args.epochs)
    elapsed = time.perf_counter() - t0

    b = res.bundle
    w = res.weights
    print(f"\n完成！耗時 {elapsed:.2f} 秒")
    print(f"完整時間軸：{b.wide_df.index[0]} ～ {b.wide_df.index[-1]}（共 {len(b.wide_df):,} 個交易日）")
    print(f"80% 訓練視窗：{len(b.train_samples):,} 筆 ｜ 20% 測試視窗：{len(b.test_samples):,} 筆 ｜ 有效公司：{res.active_company_count} / 100 家")
    print(
        f"自動最佳權重：線性回歸 {w['ridge']*100:.0f}% ／ 決策樹 {w['gbdt']*100:.0f}% ／ "
        f"神經網路 {w['nn']*100:.0f}%（NN 最佳輪數 {res.nn_best_epoch}）"
    )

    print("\n=== 20% 獨立測試集模型比較 ===")
    base_w = res.eval_base["winkler_pct"]
    model_rows = [
        ("三引擎條件波動整合 ＋ 因果 ACI", "整合輸出", res.eval_ens),
        ("分層 Huber-Ridge（HAR-EWMA-GJR）", f"{w['ridge']*100:.0f}%", res.eval_ridge),
        ("8-bin 直方圖 Huber GBDT", f"{w['gbdt']*100:.0f}%", res.eval_gbdt),
        ("三種子殘差 Huber 神經網路", f"{w['nn']*100:.0f}%", res.eval_nn),
        ("靜態歷史 Vol20 基準線", "基準線", res.eval_base),
    ]
    comp_df = pd.DataFrame([
        {
            "模型": name,
            "權重": wt,
            "波動 R²": f"{ev['vol_r2']*100:+.2f}%",
            "5 日振幅誤差": f"{ev['range_mae_pct']:.2f}%",
            "80% 涵蓋率": f"{ev['coverage80']:.1f}%",
            "50% 涵蓋率": f"{ev['coverage50']:.1f}%",
            "Winkler 評分": f"{ev['winkler_pct']:.2f}% ({(ev['winkler_pct']-base_w)/base_w*100:+.1f}%)",
        }
        for name, wt, ev in model_rows
    ])
    print(comp_df.to_string(index=False))

    print("\n=== 個股權重前 15 名（分層 Huber-Ridge） ===")
    top_df = pd.DataFrame([
        {
            "排名": i + 1,
            "公司名稱": r["company"],
            "產業族群": r["group"],
            "權重 w": f"{r['weight']:+.5f}",
            "權重強度": f"{r['abs_weight']:.5f}",
        }
        for i, r in enumerate(res.top_companies)
    ])
    print(top_df.to_string(index=False))

    # 選取要展示的日期
    if args.date is None:
        target_key = b.test_samples[-1].start_date
    elif args.date.lower() == "future":
        target_key = FUTURE_OPTION_VALUE
    else:
        target_key = args.date

    if target_key not in res.forecast_map:
        available = [k for k in res.forecast_map if k != FUTURE_OPTION_VALUE]
        raise ValueError(f"找不到日期 {target_key}（可選測試區間：{available[0]} ～ {available[-1]}，或 future）")

    fc = res.forecast_map[target_key]
    s = fc.sample
    title_start = s.display_start_date if s.is_pure_future else s.start_date
    print(f"\n=== 5 日起伏範圍預估（僅讀取 <= {s.anchor_date} · 收盤 {s.anchor_close:.2f}） ===")
    print(f"預估起始日：{title_start} ｜ 預估日波動率：{fc.pred_daily_vol*100:.2f}% / 日 ｜ 預估 5 日振幅：約 {fc.pred_swing_pct:.1f}%")

    rows = []
    hits = 0
    known = 0
    for d in fc.days:
        if d.actual_close is not None:
            known += 1
            in_band = d.p10 <= d.actual_close <= d.p90
            if in_band:
                hits += 1
            status = "命中 80% 帶" if in_band else "超出區間"
            actual_str = f"{d.actual_close:.2f}"
        else:
            status = "尚未開盤"
            actual_str = "--"
        rows.append({
            "天數": f"+{d.day} 日",
            "日期": d.date,
            "P10 下限": round(d.p10, 2),
            "P25 核心下": round(d.p25, 2),
            "P50 中位": round(d.p50, 2),
            "P75 核心上": round(d.p75, 2),
            "P90 上限": round(d.p90, 2),
            "真實收盤": actual_str,
            "狀態": status,
        })

    fc_df = pd.DataFrame(rows)
    print(fc_df.to_string(index=False))
    if known > 0:
        print(f"本次視窗 80% 起伏帶命中：{hits} / {known} 天（{hits/known*100:.0f}%）")

    if args.save_csv:
        out_path = Path(args.save_csv)
        fc_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\n已匯出預估結果至：{out_path.resolve()}")


if __name__ == "__main__":
    main()
