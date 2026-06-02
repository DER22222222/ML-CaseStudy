
# M5 Forecasting - High-Performance Time Series Pipeline

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-green.svg)](https://lightgbm.readthedocs.io/)
[![Kaggle](https://img.shields.io/badge/Kaggle-M5__Forecasting-orange.svg)](https://www.kaggle.com/c/m5-forecasting-accuracy)

本專案針對 Kaggle **M5 Forecasting - Accuracy** 競賽，建構一套具備記憶體優化、防資料洩漏特徵工程，以及異質模型融合的時間序列預測管線（Pipeline）。核心架構基於 LightGBM 的 Tweedie 損失函數，旨在預測沃爾瑪（Walmart）超過 30,000 項商品在未來 28 天的每日銷量。

---

## 核心技術與優化策略

### 1. 記憶體優化 (Memory Optimization)

M5 資料集轉換為長表格（Long Format）後資料量龐大，為防止 OOM (Out of Memory) 進行以下處理：

* **動態型態壓縮**：依據數值範圍將 `float64`/`int64` 轉換為 `float16`/`int8`，文字欄位則轉為 `category` 格式，降低 70% 以上的記憶體佔用。
* **記憶體釋放**：在管線關鍵節點執行 `del` 刪除寬表格與中間變數，並調用 `gc.collect()` 進行垃圾回收。

### 2. 特徵工程與防洩漏機制 (Feature Engineering)

針對未來 28 天的預測區間，實施嚴格的特徵防洩漏設計：

* **Lag >= 28 機制**：在非遞迴模型中，所有歷史滯後特徵（Lag）與滾動統計量（Rolling Mean/Std）均自第 28 天以前開始計算（例如 `shift(28).rolling(window).mean()`），確保訓練與推論階段的特徵分佈一致。
* **多維度特徵建構**：
  * **價格特徵**：歷史最高價、歷史均價、相對均價動能比率及折扣幅度。
  * **行事曆與 SNAP 補貼**：整合週末標記（`is_weekend`）、各州別 SNAP 補貼發放時程（CA, TX, WI 分流），以及節慶（Event）前後的效應特徵。
  * **稀疏銷量特徵**：計算過去 14 天及 28 天內的零銷量天數（Zeros Past Days），用以捕捉停售或缺貨狀態。

### 3. 雙模型融合架構 (Hybrid Ensemble Architecture)

本管線實作兩種推論策略，並於後期進行組合：

1. **Recursive Model (遞迴一步預測)**：利用 `lag_1` 至 `lag_14` 的近端特徵進行逐日推論。每完成一天的預測，即將預測值回填作為隔日的 Lag 特徵，用以捕捉短期趨勢。
2. **Non-Recursive Model (非遞迴直達預測)**：僅依賴 Lag >= 28 的長週期特徵，一次性輸出未來 28 天的預測值。特徵分佈較穩定。

* **融合策略**：採用 50/50 權重融合，或依時間切片分段混合（Day 1-14 偏重 Recursive，Day 15-28 偏重 Non-Recursive），平衡偏差（Bias）與方差（Variance）。

### 4. 損失函數與後處理優化 (Tweedie & Post-Processing)

* **Tweedie Regression**：針對商品銷量具備大量「零」且伴隨長尾正整數的分佈特性，採用 `objective: tweedie`，並將 `tweedie_variance_power` 設定於 1.1 至 1.15 區間。
* **全域乘數校準**：在推論末端引入乘數校準（如 `* 0.985`），對多層級非對稱損失進行微幅平滑收縮，以優化 WRMSSE 指標。

### 5. 提交策略與專案解耦 (Submission Strategy)

* **店別解耦訓練**：按 `store_id` 將資料拆分，獨立訓練各店模型，以降低記憶體壓力並進行在地化優化。
* **Validation 數據對齊**：為確保 Public LB 段落（Day 1914 - 1941）在推論時不產生雜訊，自動回填官方釋出的真實 Validation 銷量，使模型重心完全聚焦於 Private LB 的 Evaluation 段落（Day 1942 - 1969）。

---

## 📁 檔案結構

執行前請確保工作目錄包含以下 Kaggle 官方資料集：

```text
├── kaggle_case_study.ipynb       # 核心管線 Jupyter Notebook
├── sales_train_validation.csv    # 歷史銷量資料 (d_1 至 d_1913)
├── calendar.csv                  # 日曆與節慶活動資料
├── sell_prices.csv               # 各店商品的週價格資料
└── m5_submission_reload.csv     # 官方 Submission 範本檔
```


## 💻 快速開始

### 1. 環境準備

安裝必要的科學計算與模型庫：

**Bash**

```
pip install lightgbm pandas numpy tqdm scikit-learn
```

### 2. 執行預測

執行 `kaggle_case_study.ipynb` 中的各個單元格。管線將依序執行：

1. 資料讀取與類別型變數 `factorize` 編碼。
2. 長表格 Melt 轉換與週層級價格特徵合併。
3. 區分 Recursive / Non-Recursive 特徵群建構。
4. LightGBM 模型擬合訓練。
5. 未來 28 天的 Recursive 滾動預測與雙模型融合（Blend）。
6. 將結果轉換回 Wide Format（`F1`~`F28` 欄位），生成符合官方規範之 60,980 行 `submission.csv`。

## 📊 LightGBM 參數配置

**Python**

```
params = {
    'objective': 'tweedie',
    'tweedie_variance_power': 1.15,
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'learning_rate': 0.03,
    'num_leaves': 63,
    'min_data_in_leaf': 200,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
    'n_jobs': -1
}
```
