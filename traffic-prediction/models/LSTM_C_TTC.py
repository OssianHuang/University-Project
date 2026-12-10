# ==== LSTM for TTC Prediction (based on new dataset) ====
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==== 超參數設定 ====
timestamps = 4
feature_dim = 1
embed_dim = 8
lstm_units = 64
dense_units = 512
n_hidden = 2
batch_size = 32
learning_rate = 0.001
epochs = 100
patience = 10

# ==== 模型定義 ====
class TTCModel(nn.Module):
    def __init__(self, input_features, lstm_units, dense_units, n_hidden):
        super(TTCModel, self).__init__()
        self.lstms = nn.ModuleList([
            nn.LSTM(feature_dim, lstm_units, batch_first=True)
            for _ in range(input_features)
        ])
        fc_layers = []
        input_fc_dim = lstm_units * input_features
        for _ in range(n_hidden):
            fc_layers.append(nn.Linear(input_fc_dim, dense_units))
            fc_layers.append(nn.ReLU())
            input_fc_dim = dense_units
        self.fc_layers = nn.Sequential(*fc_layers)
        self.output_layer = nn.Linear(dense_units, 1)

    def forward(self, inputs):
        outputs = []
        for i, feat_seq in enumerate(inputs):
            _, (h, _) = self.lstms[i](feat_seq)
            outputs.append(h.squeeze(0))
        x = torch.cat(outputs, dim=1)
        x = self.fc_layers(x)
        return self.output_layer(x)

# ==== Dataset 定義 ====
class TTCDataset(Dataset):
    def __init__(self, feature_arrs, y, tag):
        self.feature_arrs = [torch.tensor(arr, dtype=torch.float32) for arr in feature_arrs]
        self.y = torch.tensor(y, dtype=torch.float32)
        self.tag = torch.tensor(tag, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        features = [arr[idx] for arr in self.feature_arrs]
        return features, self.y[idx, -1, :], self.tag[idx, -1, :]

# ==== 資料讀取與前處理 ====
df = pd.read_csv('data\merged_m06a_m05.csv', parse_dates=['timestamp'])
df = df.ffill().bfill()  # 前向 & 後向填補

df['timestamp_id'] = (
    (df['timestamp'].dt.hour * 3600 + df['timestamp'].dt.minute * 60 + df['timestamp'].dt.second) // 300
).astype(int)

time_col = 'timestamp_id'
target_col = 'ttc'
tag_col = 'tag'

feature_cols = [
    'count',
    *[c for c in df.columns if c.startswith('spdavg_')],
    *[c for c in df.columns if c.startswith('spdtrnd_')],
    *[c for c in df.columns if c.startswith('occ_')],
    '01F0248S_01F0264S_spd'
]
# 修剪資料長度使其能被 timestamps 整除
usable_len = (len(df) // timestamps) * timestamps
df = df.iloc[:usable_len]

# 轉換成 LSTM 格式資料
reshape = lambda arr, dim: arr.to_numpy().reshape(-1, timestamps, dim)
feature_arrs = [reshape(df[[col]], feature_dim) for col in feature_cols]
y = reshape(df[[target_col]], 1)
tag_arr = reshape(df[[tag_col]], 1)


# 訓練/驗證分割
split = int(len(y) * 0.3)
train_feats = [arr[:-split] for arr in feature_arrs]
val_feats = [arr[-split:] for arr in feature_arrs]
train_y, val_y = y[:-split], y[-split:]
train_tag, val_tag = tag_arr[:-split], tag_arr[-split:]

train_dataset = TTCDataset(train_feats, train_y, train_tag)
val_dataset = TTCDataset(val_feats, val_y, val_tag)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# ==== EarlyStopping 定義 ====
class EarlyStopping:
    def __init__(self, patience=10, verbose=False, path='checkpoint.pt'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.path = path

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

# ==== 模型訓練 ====
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TTCModel(len(feature_cols), lstm_units, dense_units, n_hidden).to(device)
criterion = nn.L1Loss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
early_stopping = EarlyStopping(patience=patience, verbose=True)

history = {'loss': [], 'val_loss': [], 'tag_loss': [], 'val_tag_loss': []}

for epoch in range(epochs):
    model.train()
    train_loss, train_tag_loss, tag_count = 0.0, 0.0, 0
    for features, targets, tags in train_loader:
        features = [f.to(device) for f in features]
        targets, tags = targets.to(device), tags.to(device)
        outputs = model(features)
        loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * targets.size(0)
        mask = tags == 1
        if mask.sum() > 0:
            train_tag_loss += torch.abs(outputs - targets)[mask].sum().item()
            tag_count += mask.sum().item()

    avg_train_loss = train_loss / len(train_loader.dataset)
    avg_train_tag_loss = train_tag_loss / tag_count if tag_count > 0 else 0.0

    model.eval()
    val_loss, val_tag_loss, val_tag_count = 0.0, 0.0, 0
    with torch.no_grad():
        for features, targets, tags in val_loader:
            features = [f.to(device) for f in features]
            targets, tags = targets.to(device), tags.to(device)
            outputs = model(features)
            loss = criterion(outputs, targets)
            val_loss += loss.item() * targets.size(0)
            mask = tags == 1
            if mask.sum() > 0:
                val_tag_loss += torch.abs(outputs - targets)[mask].sum().item()
                val_tag_count += mask.sum().item()

    avg_val_loss = val_loss / len(val_loader.dataset)
    avg_val_tag_loss = val_tag_loss / val_tag_count if val_tag_count > 0 else 0.0

    history['loss'].append(avg_train_loss)
    history['val_loss'].append(avg_val_loss)
    history['tag_loss'].append(avg_train_tag_loss)
    history['val_tag_loss'].append(avg_val_tag_loss)

    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | Tag Loss: {avg_train_tag_loss:.4f} | Val Tag: {avg_val_tag_loss:.4f}")

    early_stopping(avg_val_loss, model)
    if early_stopping.early_stop:
        print("Early stopping triggered.")
        break

# ==== 繪圖 ====
plt.figure(figsize=(10,5))
plt.plot(history['loss'], label='Train MAE')
plt.plot(history['val_loss'], label='Val MAE')
plt.title('Loss (MAE) over Epochs')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(10,5))
plt.plot(history['tag_loss'], label='Train Tag MAE')
plt.plot(history['val_tag_loss'], label='Val Tag MAE')
plt.title('Custom MAE (Tag=1) over Epochs')
plt.xlabel('Epoch')
plt.ylabel('MAE (Tag=1)')
plt.legend()
plt.grid()
plt.show()
