# 股票預測 · More accurate without Jenson（Python 完整版）

本資料夾為原網頁版（HTML/JS）完整移植的 **Python 模組化版本**，嚴格維持「80% 訓練 / 20% 測試」與「僅讀取前一天 `T-1` → 預估未來 5 日起伏範圍」的零洩漏設計。

## 檔案架構
- `config.py`：108 檔資產定義（TSMC ＋ 100 家影響力公司 ＋ 7 項總經指標）與資料路徑自動偵測（直接讀取 `../AI/` 中的 80/20 CSV）。
- `features.py`：資料載入、嚴格向前填補因果寬表與 133 維 `HAR-EWMA-GJR` 特徵工程。
- `models.py`：純 NumPy 實作三大引擎（不需額外安裝 PyTorch / scikit-learn）：
  1. `HierarchicalHuberRidge`：分層 Huber-Ridge 穩健線性回歸（核心 33 維 `λ=450`、100 家個股 `λ=6000`）。
  2. `HistogramHuberGBDT`：8-bin 直方圖梯度提升決策樹（55 棵淺層樹）。
  3. `ResidualHuberNN`：三種子精簡殘差 Huber 神經網路（`24 → 12` ＋ Skip Connection ＋ 完整 80% 訓練集重訓）。
- `calibration.py`：驗證集自動配權、非對稱經驗分位數校準、嚴格因果 Online ACI 與測試集評分。
- `pipeline.py`：端對端訓練與全測試集快取流程。
- `main.py`：命令列執行版（可直接輸出成績表、前 15 大權重公司與指定日期 5 日預估）。
- `web_app.py`：簡約風 Streamlit 互動網頁版（含 20 年時間軸與訓練後 `±15 天` 自動聚焦）。

## 快速啟動

### 1. 命令列模式（CLI）
```powershell
cd "d:\web\股票\python_version"
python main.py
```
指定查詢特定日期或最新未來 5 日、並匯出 CSV：
```powershell
python main.py --date 2024-07-15
python main.py --date future --save-csv future_5d.csv
```

### 2. 互動網頁模式（Streamlit）
```powershell
cd "d:\web\股票\python_version"
streamlit run web_app.py
```
