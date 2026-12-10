import pandas as pd
import os

# target_pairs = [ # 南北向路段
#         ('01F0256N', '01F0233N'),
#         ('01F0248S', '01F0264S')
#     ]

def process_m05_spdavg_data(folder_path):
    #
    # From: m05_features_v1_spdavg.csv
    # To:   m05_specific_route_spdavg_flat_with_state.csv
    # 檔案路徑設定
    input_file = os.path.join(folder_path, 'm05_features_v1_spdavg.csv')
    output_file = os.path.join(folder_path, 'm05_specific_route_spdavg_flat_with_state.csv')

    # :white_check_mark: 讀取原始資料
    df = pd.read_csv(input_file)

    # :white_check_mark: 篩選指定路段資料
    filtered_df = df[
        (df['GantryFrom'] == '01F0248S') & (df['GantryTo'] == '01F0264S')
    ].copy()

    # :white_check_mark: 轉換 timestamp 為 datetime
    filtered_df['timestamp'] = pd.to_datetime(filtered_df['timestamp'])

    # ✅ 新增：刪除假日資料（星期六 = 5，星期日 = 6）
    filtered_df = filtered_df[~filtered_df['timestamp'].dt.weekday.isin([5, 6])]

    # :white_check_mark: 新增 gantry_pair 欄位並 pivot
    filtered_df['gantry_pair'] = filtered_df['GantryFrom'] + '_' + filtered_df['GantryTo'] + '_spd'
    df_flat = filtered_df.pivot(index='timestamp', columns='gantry_pair', values='weighted_avg').reset_index()

    # :white_check_mark: 計算 traffic_state
    speed_col = '01F0248S_01F0264S_spd'
    df = df_flat.copy()
    df = df.sort_values('timestamp').reset_index(drop=True)
    traffic_state = []
    prev_state = 1 if df.loc[0, speed_col] < 60 else 0
    traffic_state.append(prev_state)

    for i in range(1, len(df)):
        speed = df.loc[i, speed_col]
        if prev_state == 1 and speed > 80:
            curr_state = 0  # 塞車解除
        elif prev_state == 0 and speed < 60:
            curr_state = 1  # 開始塞車
        else:
            curr_state = prev_state
        traffic_state.append(curr_state)
        prev_state = curr_state

    df['traffic_state'] = traffic_state

    # :white_check_mark: 計算 TTC 和 TTF
    MAX_LOOKAHEAD = 37
    ttc_list = []
    for i in range(len(df)):
        if df.loc[i, 'traffic_state'] == 1:
            ttc_list.append(0)
        else:
            found = False
            for j in range(i + 1, min(i + 1 + MAX_LOOKAHEAD, len(df))):
                if df.loc[j, 'traffic_state'] == 1:
                    ttc_list.append(j - i)
                    found = True
                    break
            if not found:
                ttc_list.append(MAX_LOOKAHEAD)

    ttf_list = []
    for i in range(len(df)):
        if df.loc[i, 'traffic_state'] == 0:
            ttf_list.append(0)
        else:
            found = False
            for j in range(i + 1, min(i + 1 + MAX_LOOKAHEAD, len(df))):
                if df.loc[j, 'traffic_state'] == 0:
                    ttf_list.append(j - i)
                    found = True
                    break
            if not found:
                ttf_list.append(MAX_LOOKAHEAD)

    df['ttc'] = ttc_list
    df['ttf'] = ttf_list

    # ✅ 新增 tag 欄位：state 轉換點及前後 6 筆皆標記為 1，其餘為 0
    tag = [0] * len(df)
    for i in range(1, len(df)):
        if df.loc[i, 'traffic_state'] != df.loc[i - 1, 'traffic_state']:
            start = max(0, i - 6)
            end = min(len(df), i + 7)  # +7 是因為 range 不包含尾端
            for j in range(start, end):
                tag[j] = 1

    df['tag'] = tag

    # :white_check_mark: 儲存最終檔案
    df.to_csv(output_file, index=False)
    print(f":white_check_mark: 處理完成，結果已儲存為 {output_file}")

process_m05_spdavg_data("")
