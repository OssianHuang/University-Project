import pandas as pd
import os

def merge_m06a_m05(folder_path):
    """
    From:   M06A_25100_S_up_count.csv
            merged_m05_weekdays_only.csv
            
    To:     merged_m06a_m05.csv
    """
    # 組合完整檔案路徑
    file_m06a = os.path.join(folder_path, 'M06A_25100_S_up_count.csv')
    file_m05 = os.path.join(folder_path, 'merged_m05_weekdays_only.csv')
    output_file = os.path.join(folder_path, 'merged_m06a_m05.csv')

    # 讀取 CSV 檔案
    df_m06a = pd.read_csv(file_m06a)
    df_m05 = pd.read_csv(file_m05)

    # 欄位名稱標準化
    df_m06a = df_m06a.rename(columns={'DetectionTime': 'timestamp'})

    # 轉換時間欄位格式
    df_m06a['timestamp'] = pd.to_datetime(df_m06a['timestamp'])
    df_m05['timestamp'] = pd.to_datetime(df_m05['timestamp'])

    # 合併資料
    merged_df = pd.merge(df_m06a, df_m05, on='timestamp', how='inner')

    # 輸出 CSV
    merged_df.to_csv(output_file, index=False)
    print(f'合併完成，結果已儲存為 {output_file}')
