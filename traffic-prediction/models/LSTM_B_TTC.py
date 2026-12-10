import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==== 超參數 (與 Keras 版本一致) ====
timestep = 4         # 時序長度
vd_dim = 1             # VD 特徵維度
m04_dim = 1            # M04A 特徵維度
date_vocab = 288       # 日期詞彙量
embed_dim = 8          # 日期 embedding 維度
lstm_units = 64        # LSTM 輸出維度
dense_units = 2048     # 全連接層 units 數
n_hidden = 3           # 隱藏層數量
batch_size = 32        # 批次大小
learning_rate = 0.001  # 學習率
epochs = 100           # 訓練週期
patience = 10          # Early stopping 耐心值

# ==== 1. 定義 PyTorch 模型 ====


class TrafficModel(nn.Module):
    def __init__(self, date_vocab, embed_dim, lstm_units, dense_units,
                 n_hidden, vd_model_list, m04a_model_list):
        super(TrafficModel, self).__init__()
        self.lstm_units = lstm_units

        # 日期 Embedding + LSTM
        self.date_emb = nn.Embedding(date_vocab, embed_dim)
        self.date_lstm = nn.LSTM(embed_dim, lstm_units, batch_first=True)

        # 動態建立各 feature 的 RNN
        self.vd_rnns = nn.ModuleList([
            self._build_rnn(model_type, input_size=1)
            for model_type in vd_model_list
        ])
        self.m04a_rnns = nn.ModuleList([
            self._build_rnn(model_type, input_size=1)
            for model_type in m04a_model_list
        ])

        # 全連接層
        num_rnns = 1 + len(vd_model_list) + len(m04a_model_list)
        input_fc_dim = num_rnns * lstm_units
        layers = []
        for _ in range(n_hidden):
            layers.append(nn.Linear(input_fc_dim, dense_units))
            layers.append(nn.ReLU())
            input_fc_dim = dense_units
        self.fc_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(dense_units, 1)

    def _build_rnn(self, model_type, input_size):
        model_type = model_type.upper()
        if model_type == "GRU":
            return nn.GRU(input_size, self.lstm_units, batch_first=True)
        elif model_type == "RNN":
            return nn.RNN(input_size, self.lstm_units, batch_first=True)
        else:
            return nn.LSTM(input_size, self.lstm_units, batch_first=True)

    def forward(self, inputs_array):
        date_in = inputs_array[0]        # shape (batch, seq, 1)
        vd_ins = inputs_array[1:1+len(self.vd_rnns)]        # list of tensors (batch, seq, 1)
        m04a_ins = inputs_array[-len(self.m04a_rnns):]    # list of tensors (batch, seq, 1)

        lstm_outputs = []

        # ---- 日期處理 ----
        assert date_in.size(-1) == 1, "最後一維必須是 1 才能用 squeeze(-1)"
        date_emb = self.date_emb(date_in.squeeze(-1))  # (batch, seq, embed)
        _, (date_h, _) = self.date_lstm(date_emb)      # date_h: (num_layers, batch, hidden)
        date_h_last = date_h[-1]                       # (batch, hidden)
        lstm_outputs.append(date_h_last)

        # ---- VD features ----
        if len(vd_ins) != len(self.vd_rnns):
            raise ValueError(f"vd_ins length {len(vd_ins)} != vd_rnns {len(self.vd_rnns)}")
        for rnn_model, vd_in in zip(self.vd_rnns, vd_ins):
            out, hidden = rnn_model(vd_in)   # out: (batch, seq, hidden), hidden: h_n or (h_n,c_n)
            # 如果是 LSTM，hidden 會是 (h_n, c_n)
            if isinstance(hidden, tuple):
                h_n = hidden[0]   # 取 h_n
            else:
                h_n = hidden
            h_last = h_n[-1]     # 取最後一層 (batch, hidden)
            lstm_outputs.append(h_last)

        # ---- M04A features ----
        if len(m04a_ins) != len(self.m04a_rnns):
            raise ValueError(f"m04a_ins length {len(m04a_ins)} != m04a_rnns {len(self.m04a_rnns)}")
        for rnn_model, m04a_in in zip(self.m04a_rnns, m04a_ins):
            out, hidden = rnn_model(m04a_in)
            if isinstance(hidden, tuple):
                h_n = hidden[0]
            else:
                h_n = hidden
            h_last = h_n[-1]
            lstm_outputs.append(h_last)

        # ---- 融合與輸出 ----
        x = torch.cat(lstm_outputs, dim=1)  # (batch, num_features * hidden)
        x = self.fc_layers(x)
        y_t = self.output_layer(x)
        return y_t

# ==== 2. 定義 PyTorch Dataset ====


class TrafficDataset(Dataset):
    def __init__(self, data_dict, y, tag):
        self.date_arr = torch.tensor(data_dict['date_id'], dtype=torch.long)
        self.vd_arrs = [torch.tensor(arr, dtype=torch.float32)
                        for arr in data_dict['vd_feats']]
        self.m04a_arrs = [torch.tensor(arr, dtype=torch.float32)
                          for arr in data_dict['m04a_feats']]
        self.y = torch.tensor(y, dtype=torch.float32)
        self.tag = torch.tensor(tag, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # 我們只需要 t 時刻的目標值，且 LSTM 輸入是 (batch, seq, feature)，
        # 但我們的目標值通常是單一值或 (batch, 1)。
        # Keras 模型輸出 (None, 1)，PyTorch 輸出 (batch, 1)。
        # Keras 資料 y 是 (n_samples, timestamps, 1)，但只用了 t 時刻。
        # 我們這裡取最後一個時間步的 y 值。
        inputs_array = [self.date_arr[idx]] + [vd_arr[idx] for vd_arr in self.vd_arrs] + [m04a_arr[idx] for m04a_arr in self.m04a_arrs]
        return inputs_array, self.y[idx], self.tag[idx]


# ==== 3. 資料載入與前處理 ====
# 注意：請確保 '..\\data\\merged_fixed.parquet' 路徑是正確的
try:
    # merged_m05_weekdays_only.csv 是 m05 ttc/ttf 檔案已在git上
    df = pd.read_csv(
        r'data\merged_m05_weekdays_only.csv', index_col='timestamp')
    df.index.name = 'DataCollectTime'
    df.reset_index(inplace=True)
    df['DataCollectTime'] = pd.to_datetime(df['DataCollectTime'])
    df['DataCollectTime'] = (
        (
            df['DataCollectTime'].dt.hour * 3600 +
            df['DataCollectTime'].dt.minute * 60 +
            df['DataCollectTime'].dt.second
        ) // 300
    ).astype('int64')

    time_col = 'DataCollectTime'
    vd_cols = df.columns[1:1+21]
    m04a_cols = df.columns[1+21:1+21+1]
    feature_cols = list(vd_cols) + list(m04a_cols)
    print(f"Feature columns: {feature_cols}")
    target_col = "ttf"  # or "ttf"
    tag_col = 'tag'

    # 使用sliding window取代「不重疊切分(舊的作法，疑似錯誤)」
    def create_dataset(series, timestep):
        # 轉成numpy.ndarray(numpy陣列)
        assert isinstance(series, pd.Series), "輸入非 series"
        arr = series.to_numpy()
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        X = []
        for i in range(len(arr) - timestep + 1):
            X.append(arr[i:(i + timestep), 0])
        X = np.array(X)  # (n_samples, timestep)
        return X[:, :, None]  # (n_samples, timestep, 1)

    def create_targets(series, timestep):
        # 轉成numpy.ndarray(numpy陣列)
        assert isinstance(series, pd.Series), "輸入非 series"
        arr = series.to_numpy()
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        y_list = []
        for i in range(len(arr) - timestep + 1):
            y_list.append(arr[i + timestep - 1, 0])  # 下一步預測值
        y_arr = np.array(y_list).reshape(-1, 1)  # (n_samples, 1)
        return y_arr

    date_arr = create_dataset(df[time_col], timestep)
    vd_arrs = [create_dataset(df[col], timestep) for col in vd_cols]
    m04a_arrs = [create_dataset(df[col], timestep) for col in m04a_cols]
    y = create_targets(df[target_col], timestep)          # (n_samples, 1)
    tag_arr = create_targets(df[tag_col], timestep)       # (n_samples, 1)
    
    print("==========驗證資料讀取正確性：==========")
    print(f"date_arr shape: {date_arr.shape}")
    for i, vd_arr in enumerate(vd_arrs):
        print(f"vd_arrs[{i}] shape: {vd_arr.shape}")
    for i, m04a_arr in enumerate(m04a_arrs):
        print(f"m04a_arrs[{i}] shape: {m04a_arr.shape}")
    print(f"y shape: {y.shape}")
    print(f"tag_arr shape: {tag_arr.shape}")
    print("=====================================")

    # 分割資料
    split_amount = int(len(date_arr) * 0.3)
    train_date = date_arr[:-1*split_amount]
    val_date = date_arr[-1*split_amount:]
    train_vd = [arr[:-1*split_amount] for arr in vd_arrs]
    val_vd = [arr[-1*split_amount:] for arr in vd_arrs]
    train_m04a = [arr[:-1*split_amount] for arr in m04a_arrs]
    val_m04a = [arr[-1*split_amount:] for arr in m04a_arrs]
    train_y = y[:-1*split_amount]
    val_y = y[-1*split_amount:]
    train_tag = tag_arr[:-1*split_amount]
    val_tag = tag_arr[-1*split_amount:]

    train_data_dict = {'date_id': train_date,
                       'vd_feats': train_vd, 'm04a_feats': train_m04a}
    val_data_dict = {'date_id': val_date,
                     'vd_feats': val_vd, 'm04a_feats': val_m04a}

    # 建立 Dataset 和 DataLoader
    train_dataset = TrafficDataset(train_data_dict, train_y, train_tag)
    val_dataset = TrafficDataset(val_data_dict, val_y, val_tag)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    data_loaded = True

except FileNotFoundError:
    print("Error: Parquet file not found. Please check the path.")
    print("Cannot proceed with training without data. Skipping training and plotting.")
    data_loaded = False
except Exception as e:
    print(f"An error occurred during data loading: {e}")
    print("Cannot proceed with training without data. Skipping training and plotting.")
    data_loaded = False


# ==== 4. Early Stopping ====
class EarlyStopping:
    def __init__(self, patience=10, verbose=False, delta=0, path=f'_{target_col}.pt'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf  # <-- Changed from np.Inf to np.inf
        self.delta = delta
        self.path = path

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(
                    f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(
                f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss


def set_vd_model_list(vd_dict=None):
    vd_column = ['spdavg_VD-N1-S-23.900-M-LOOP', 'spdtrnd_VD-N1-S-23.900-M-LOOP',
       'occ_VD-N1-S-23.900-M-LOOP', 'spdavg_VD-N1-S-24.400-M-RS',
       'spdtrnd_VD-N1-S-24.400-M-RS', 'occ_VD-N1-S-24.400-M-RS',
       'spdavg_VD-N1-S-25.440-N-LOOP', 'spdtrnd_VD-N1-S-25.440-N-LOOP',
       'occ_VD-N1-S-25.440-N-LOOP', 'spdavg_VD-N1-S-25.850-M-LOOP',
       'spdtrnd_VD-N1-S-25.850-M-LOOP', 'occ_VD-N1-S-25.850-M-LOOP',
       'spdavg_VD-N1-S-26.350-M-RS', 'spdtrnd_VD-N1-S-26.350-M-RS',
       'occ_VD-N1-S-26.350-M-RS', 'spdavg_VD-N1-S-26.750-N-LOOP',
       'spdtrnd_VD-N1-S-26.750-N-LOOP', 'occ_VD-N1-S-26.750-N-LOOP',
       'spdavg_VD-N1-S-28.840-M-RS', 'spdtrnd_VD-N1-S-28.840-M-RS',
       'occ_VD-N1-S-28.840-M-RS']
    
    if vd_dict is None:
        vd_dict = {
            'spdavg_VD-N1-S-23.900-M-LOOP'      :'GRU', 
            'spdtrnd_VD-N1-S-23.900-M-LOOP'     :'GRU',
            'occ_VD-N1-S-23.900-M-LOOP'         :'GRU', 
            'spdavg_VD-N1-S-24.400-M-RS'        :'GRU',
            'spdtrnd_VD-N1-S-24.400-M-RS'       :'GRU', 
            'occ_VD-N1-S-24.400-M-RS'           :'GRU',
            'spdavg_VD-N1-S-25.440-N-LOOP'      :'GRU', 
            'spdtrnd_VD-N1-S-25.440-N-LOOP'     :'GRU',
            'occ_VD-N1-S-25.440-N-LOOP'         :'GRU', 
            'spdavg_VD-N1-S-25.850-M-LOOP'      :'GRU',
            'spdtrnd_VD-N1-S-25.850-M-LOOP'     :'GRU', 
            'occ_VD-N1-S-25.850-M-LOOP'         :'GRU',
            'spdavg_VD-N1-S-26.350-M-RS'        :'GRU', 
            'spdtrnd_VD-N1-S-26.350-M-RS'       :'GRU',
            'occ_VD-N1-S-26.350-M-RS'           :'GRU', 
            'spdavg_VD-N1-S-26.750-N-LOOP'      :'GRU',
            'spdtrnd_VD-N1-S-26.750-N-LOOP'     :'GRU', 
            'occ_VD-N1-S-26.750-N-LOOP'         :'GRU',
            'spdavg_VD-N1-S-28.840-M-RS'        :'GRU', 
            'spdtrnd_VD-N1-S-28.840-M-RS'       :'GRU',
            'occ_VD-N1-S-28.840-M-RS'           :'GRU'
        }
    result = []

    for column in vd_column:
        if column in vd_dict:
            result.append(vd_dict[column])
        else:
            raise Exception('No such column')
    return result

def set_m04a_model_list(m04a_dict=None):
    m04a_column = ['01F0248S_01F0264S_spd']
    if m04a_dict is None:
        m04a_dict = {
            '01F0248S_01F0264S_spd'             :"GRU"
        }
    result = []

    for column in m04a_column:
        if column in m04a_dict:
            result.append(m04a_dict[column])
        else:
            raise Exception('No such column')
    return result

# ==== 5. 訓練迴圈 (僅在資料載入成功時執行) ====
if data_loaded:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    vd_model_list = set_vd_model_list()
    m04a_model_list = set_m04a_model_list()

    model = TrafficModel(date_vocab, embed_dim, lstm_units, dense_units,
                         n_hidden, vd_model_list, m04a_model_list).to(device)
    criterion = nn.L1Loss()  # MAE Loss
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    early_stopping = EarlyStopping(patience=patience, verbose=True)

    history = {
        'loss': [], 'val_loss': [],
        'mae': [], 'val_mae': [],
        'tag_mae': [], 'val_tag_mae': []
    }

    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        train_mae_sum = 0.0
        train_tag_mae_sum = 0.0
        train_tag_count = 0
        for inputs_array, targets, tags in train_loader:
            # 將輸入資料移至 device
            inputs_array = [inp.to(device) for inp in inputs_array]
            targets = targets.to(device)
            tags = tags.to(device)

            outputs = model(inputs_array)
            loss = criterion(outputs, targets)
            
            # backward pass
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            train_loss_sum += loss.item() * targets.size(0)
            train_mae_sum += nn.functional.l1_loss(
                outputs, targets, reduction='sum').item()
            mask = (tags == 1)
            if mask.sum() > 0:
                train_tag_mae_sum += torch.abs(outputs - targets)[mask].sum().item()
                train_tag_count += mask.sum().item()

        avg_train_loss = train_loss_sum / len(train_loader.dataset)
        avg_train_mae = train_mae_sum / len(train_loader.dataset)
        avg_train_tag_mae = (train_tag_mae_sum / train_tag_count
                             if train_tag_count > 0 else 0.0)
        history['loss'].append(avg_train_loss)
        history['mae'].append(avg_train_mae)
        history['tag_mae'].append(avg_train_tag_mae)

        # valid stage
        model.eval()
        val_loss_sum = 0.0
        val_mae_sum = 0.0
        val_tag_mae_sum = 0.0
        val_tag_count = 0
        with torch.no_grad():
            for inputs_array, targets, tags in val_loader:
                inputs_array = [inp.to(device) for inp in inputs_array]
                targets = targets.to(device)
                tags = tags.to(device)

                outputs = model(inputs_array)
                
                loss = criterion(outputs, targets)
                val_loss_sum += loss.item() * targets.size(0)
                val_mae_sum += nn.functional.l1_loss(
                    outputs, targets, reduction='sum').item()
                mask = (tags == 1)
                if mask.sum() > 0:
                    val_tag_mae_sum += torch.abs(outputs - targets)[mask].sum().item()
                    val_tag_count += mask.sum().item()

        avg_val_loss = val_loss_sum / len(val_loader.dataset)
        avg_val_mae = val_mae_sum / len(val_loader.dataset)
        avg_val_tag_mae = (val_tag_mae_sum / val_tag_count
                           if val_tag_count > 0 else 0.0)
        history['val_loss'].append(avg_val_loss)
        history['val_mae'].append(avg_val_mae)
        history['val_tag_mae'].append(avg_val_tag_mae)

        print(
            f'Epoch [{epoch+1}/{epochs}], '
            f'Train Loss: {avg_train_loss:.4f}, Train MAE: {avg_train_mae:.4f}, '
            f'Train Tag MAE: {avg_train_tag_mae:.4f}, '
            f'Val Loss: {avg_val_loss:.4f}, Val MAE: {avg_val_mae:.4f}, '
            f'Val Tag MAE: {avg_val_tag_mae:.4f}'
        )

        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping")
            break

    # 載入最佳模型權重
    model.load_state_dict(torch.load(f'_{target_col}.pt', weights_only=True))
    print("Loaded best model weights.")

    # ==== 6. 評估與繪圖 ====

    # 評估 (使用最後儲存的最佳模型)
    model.eval()
    final_val_mae_sum = 0.0
    final_tag_mae_sum = 0.0
    final_tag_count = 0
    with torch.no_grad():
        for inputs_array, targets, tags in val_loader:
            inputs_array = [inp.to(device) for inp in inputs_array]
            targets = targets.to(device)
            tags = tags.to(device)
            outputs = model(inputs_array)
            final_val_mae_sum += nn.functional.l1_loss(
                outputs, targets, reduction='sum').item()
            mask = (tags == 1)
            if mask.sum() > 0:
                final_tag_mae_sum += torch.abs(outputs - targets)[mask].sum().item()
                final_tag_count += mask.sum().item()

    final_val_mae = final_val_mae_sum / len(val_loader.dataset)
    final_tag_mae = (final_tag_mae_sum / final_tag_count
                     if final_tag_count > 0 else 0.0)
    print(f"Validation MAE: {final_val_mae:.4f}, Tag MAE: {final_tag_mae:.4f}")

    # 繪製 loss 曲線
    plt.figure(figsize=(10, 5), dpi=150)
    plt.plot(history['loss'], label='train_loss')
    plt.plot(history['val_loss'], label='val_loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MAE)')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    # 🔹設定 y 軸範圍與刻度
    min_loss = min(*history['loss'], *history['val_loss'])
    max_loss = max(*history['loss'], *history['val_loss'])
    plt.ylim(min_loss, max_loss)
    # plt.yticks(np.arange(min_loss, max_loss, 0.5))  # 每隔 1.0 一個刻度

    plt.tight_layout()

    plt.show()

    # # 繪製 MAE 曲線 (與 Loss 相同，因為我們用 MAE 作為 Loss)
    plt.figure(figsize=(10, 5), dpi=150)
    plt.plot(history['mae'], label='train_mae')
    plt.plot(history['val_mae'], label='val_mae')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.title('Training and Validation MAE')
    plt.legend()
    plt.grid(True)

    # 🔹設定 y 軸範圍與刻度
    min_mae = min(*history['mae'], *history['val_mae'])
    max_mae = max(*history['mae'], *history['val_mae'])
    plt.ylim(min_loss, max_loss)
    # plt.yticks(np.arange(0, 5.5, 0.5))  # 每隔 1.0 一個刻度

    plt.tight_layout()

    plt.show()

    # 繪製依 tag=1 過濾後的 MAE 曲線
    plt.figure(figsize=(10, 5), dpi=150)
    plt.plot(history['tag_mae'], label='train_tag_mae')
    plt.plot(history['val_tag_mae'], label='val_tag_mae')
    plt.xlabel('Epoch')
    plt.ylabel('MAE (tag=1)')
    plt.title('Training and Validation MAE for tag=1')
    plt.legend()
    plt.grid(True)

    # 🔹設定 y 軸範圍與刻度
    plt.ylim(14, 20)
    plt.yticks(range(14, 21, 1))  # 每隔 1.0 一個刻度

    plt.tight_layout()

    plt.show()

    # 印出模型結構 (基本版)
    print("\nModel Structure:")
    print(model)

else:
    print("Model training and evaluation skipped due to data loading issues.")
