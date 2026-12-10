# 國道一號交通壅塞預測

**國立成功大學工業與資訊管理學系｜團隊畢業專題**  
**研究路段：國道一號圓山至三重（南向）**

高速公路即時路況能顯示目前車速，但用路人也需要知道還要等多久才會恢復通暢。我們使用高速公路局的交通資料，將車速、車流量、占有率等資訊整理成時間序列，比較不同模型預測壅塞開始與解除的表現。

[專題海報（PDF）](report/project-poster.pdf) · [完整專題報告（PDF）](report/traffic-prediction-report.pdf) · [LSTM 程式](models/) · [資料前處理](data_code/)

## 我的貢獻

主要負責 **LSTM 模型的實作、訓練與參數調整**，並參與資料前處理。將交通特徵轉成模型可用的時間序列，使用並行的循環網路分別處理特徵，再串接各分支的最後隱藏狀態，透過全連接層輸出預測。 超參數採Optuna自動調整。
下表依程式實際讀取的輸入與標籤整理。

| 程式 | 訓練資料 | 預測目標 | 實作差異 |
| --- | --- | --- | --- |
| [LSTM A](models/LSTM_A_TTC.py) | `merged_37.parquet` | `m06_ttc`，距離進入壅塞的時間 | 使用滑動視窗、時段嵌入及可設定的特徵分支。 |
| [LSTM B](models/LSTM_B_TTC.py) | `merged_m05_weekdays_only.csv` | `ttf`，距離恢復通暢的時間 | 延續 A 的分支設計，改以平日資料與 TTF 標籤訓練。原始檔名保留 `TTC`。 |
| [LSTM C](models/LSTM_C_TTC.py) | `merged_m06a_m05.csv` | `ttc`，距離進入壅塞的時間 | 以不重疊的時間視窗切分資料，以獨立的 LSTM 處理各交通特徵。 |

## 最終結果

- **競賽入圍**｜本專題入圍交通部高速公路局「114 年國道智慧交通管理創意競賽－國道車流行為 AI 分析與應用」學生組。[查看入圍作品獎狀（PDF）](report/competition-finalist-certificate.pdf)
- 報告為團隊成果，完整組員及指導教授名單見[報告封面](report/traffic-prediction-report.pdf)。
- `models/` 保留三份原始 PyTorch 腳本，`data_code/` 保留全部 11 個來源檔案。訓練輸入資料與權重需另外取得，且腳本中的資料路徑可能需要配合環境調整。
