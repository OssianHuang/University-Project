import pandas as pd
import os

def process_and_merge_data(folder_path): #傳入兩個檔案所在之路徑(需在同一資料夾)
    # From: vd_features_v1_flat.csv 
    #       m05_specific_route_spdavg_first_with_state.csv

    # To:   merged_m05_weekdays_only.csv


    # 定義兩個檔案的完整路徑
    vd_file = os.path.join(folder_path, "vd_features_v1_flat.csv")
    m05_file = os.path.join(folder_path, "m05_specific_route_spdavg_flat_with_state.csv")
    output_file = os.path.join(folder_path, "merged_m05_weekdays_only.csv")

    # 讀取 CSV 檔案
    df_vd = pd.read_csv(vd_file)
    df_m05 = pd.read_csv(m05_file)

    # 整理時間欄位
    df_vd.rename(columns={'DataCollectTime': 'timestamp'}, inplace=True)
    df_vd['timestamp'] = pd.to_datetime(df_vd['timestamp'])
    df_m05['timestamp'] = pd.to_datetime(df_m05['timestamp'])

    # 對df_vd所有欄位進行nan填充
    df_vd = df_vd.bfill().ffill()

    # 合併兩份資料
    merged_df = pd.merge(df_vd, df_m05, on='timestamp', how='inner')

    # 建立 weekday 欄位並過濾平日（週一至週五）
    merged_df['weekday'] = merged_df['timestamp'].dt.weekday
    df_weekdays = merged_df[merged_df['weekday'] < 5].copy()
    df_weekdays.drop(columns=['weekday'], inplace=True)

    # 儲存結果
    df_weekdays.to_csv(output_file, index=False)
    print(f"✅ 合併與過濾完成，已儲存為 {output_file}")
    
process_and_merge_data("")