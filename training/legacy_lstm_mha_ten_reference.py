# -*- coding: utf-8 -*-
"""Historical reference copy of the original lstm-mha-ten.py training script.

Source: original research script lstm-mha-ten.py supplied with the project (64-unit
LSTM + 4-head MHA, 900-row x 10-feature Excel windows).

This file is kept ONLY as a reference.  It is not imported by the platform or
by training/train.py.  The active training entry point is training/train.py,
which imports the exact model class from POS_D2_Panel12.23/lstm_mha_ten.py.

Changes relative to the original script:
  * personal absolute data_dir removed -> command line --data-dir;
  * top-level experiment loop moved into main() and guarded by __main__;
  * matplotlib forced to Agg when headless (no interactive blocking);
  * original label rule int(file[0]) and random per-window 80/20 split are
    preserved here only to document the historical experiment; do NOT use
    them for new training (see docs/12.23/模型训练交接说明.md).
Dependencies of this reference (pandas, scikit-learn, seaborn) are optional
for the handover; the active training scripts need only numpy + torch.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import KFold  # kept for reference parity

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.depth = embed_dim // num_heads
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.fc_out = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        batch_size = x.shape[0]
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        Q = Q.view(batch_size, -1, self.num_heads, self.depth).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.depth).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.depth).transpose(1, 2)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.depth ** 0.5)
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_output = torch.matmul(attention_weights, V)
        attention_output = attention_output.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim)
        return self.fc_out(attention_output)


class FatigueDetectionModel(nn.Module):
    def __init__(self, input_dim, lstm_units=64, attention_heads=4, dropout_rate=0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, lstm_units, batch_first=True, bidirectional=False)
        self.attention = MultiHeadSelfAttention(embed_dim=lstm_units, num_heads=attention_heads)
        self.fc1 = nn.Linear(lstm_units, 32)
        self.fc2 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.attention(x)
        x = self.dropout(F.relu(self.fc1(x[:, -1, :])))
        x = self.fc2(x)
        return x


def load_data(fold_dir):
    X_data, y_data = [], []
    for file in os.listdir(fold_dir):
        if file.endswith(".xlsx"):
            file_path = os.path.join(fold_dir, file)
            df = pd.read_excel(file_path)
            # original column positions from its Excel feature tables
            selected_columns = df.columns[[1, 3, 4, 5, 6, 8, 9, 10, 11, 12]]
            features = df[selected_columns].values
            # historical label rule: first character of the filename (unsafe for 10_*.xlsx)
            label = int(file[0])
            scaler = MinMaxScaler()
            features = scaler.fit_transform(features)
            X_data.append(features)
            y_data.append(label)
    X_data = torch.tensor(np.asarray(X_data), dtype=torch.float32)
    y_data = torch.tensor(y_data, dtype=torch.float32).unsqueeze(1)
    return X_data, y_data


def train_model(train_loader, val_loader, model, criterion, optimizer, epochs=80):
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_val_acc, best_model_state = 0.0, None
    for epoch in range(epochs):
        model.train()
        total_loss = correct = total = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            preds = torch.sigmoid(outputs).round()
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)
        train_losses.append(total_loss / len(train_loader))
        train_accs.append(correct / total)
        model.eval()
        val_loss = val_correct = val_total = 0
        with torch.no_grad():
            for X_val, y_val in val_loader:
                X_val, y_val = X_val.to(DEVICE), y_val.to(DEVICE)
                val_outputs = model(X_val)
                val_loss += criterion(val_outputs, y_val).item()
                preds = torch.sigmoid(val_outputs).round()
                val_correct += (preds == y_val).sum().item()
                val_total += y_val.size(0)
        val_losses.append(val_loss / len(val_loader))
        val_accs.append(val_correct / val_total)
        if val_accs[-1] > best_val_acc:
            best_val_acc = val_accs[-1]
            best_model_state = model.state_dict()
        print(f"Epoch {epoch + 1}/{epochs}: Train Loss: {train_losses[-1]:.4f}, Train Acc: {train_accs[-1]:.4f}, "
              f"Val Loss: {val_losses[-1]:.4f}, Val Acc: {val_accs[-1]:.4f}")
    return best_model_state, train_losses, val_losses, train_accs, val_accs


def evaluate_model(model, test_loader):
    model.eval()
    test_correct = test_total = 0
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for X_test, y_test in test_loader:
            X_test, y_test = X_test.to(DEVICE), y_test.to(DEVICE)
            test_outputs = model(X_test)
            probs = torch.sigmoid(test_outputs)
            preds = probs.round()
            all_probs.extend(probs.cpu().numpy().flatten())
            all_preds.extend(preds.cpu().numpy().flatten())
            all_labels.extend(y_test.cpu().numpy().flatten())
            test_correct += (preds == y_test).sum().item()
            test_total += y_test.size(0)
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    return (test_correct / test_total, precision_score(all_labels, all_preds), recall_score(all_labels, all_preds),
            f1_score(all_labels, all_preds), roc_auc_score(all_labels, all_probs))


def main():
    parser = argparse.ArgumentParser(description="原始 10 折逐窗随机划分实验（仅历史参考，不推荐）")
    parser.add_argument("--data-dir", required=True, help="原版 ten-cut1 目录，包含 1..10 十个子文件夹")
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    data_dir = args.data_dir
    fold_dirs = [os.path.join(data_dir, f"{i}") for i in range(1, 11)]
    all_metrics = []
    for fold_idx, test_dir in enumerate(fold_dirs, 1):
        print(f"\n=== Processing Fold {fold_idx} ===")
        X_test, y_test = load_data(test_dir)
        test_loader = DataLoader(torch.utils.data.TensorDataset(X_test, y_test), batch_size=32, shuffle=False)
        X_train_all, y_train_all = [], []
        for train_dir in fold_dirs:
            if train_dir != test_dir:
                X_train, y_train = load_data(train_dir)
                X_train_all.append(X_train)
                y_train_all.append(y_train)
        X_train_all = torch.cat(X_train_all, dim=0)
        y_train_all = torch.cat(y_train_all, dim=0)
        total_size = len(X_train_all)
        train_size = int(0.8 * total_size)
        val_size = total_size - train_size
        train_dataset, val_dataset = random_split(
            torch.utils.data.TensorDataset(X_train_all, y_train_all), [train_size, val_size])
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        model = FatigueDetectionModel(input_dim=10, lstm_units=64, attention_heads=4, dropout_rate=0.3).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        best_model_state, *_ = train_model(train_loader, val_loader, model, criterion, optimizer, epochs=args.epochs)
        model.load_state_dict(best_model_state)
        test_acc, precision, recall, f1, roc_auc = evaluate_model(model, test_loader)
        all_metrics.append({"fold": fold_idx, "accuracy": test_acc, "precision": precision,
                            "recall": recall, "f1": f1, "roc_auc": roc_auc})
        print(f"Fold {fold_idx}: Acc {test_acc:.4f} P {precision:.4f} R {recall:.4f} F1 {f1:.4f} AUC {roc_auc:.4f}")
    print("\n=== Cross-Validation Results ===")
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"Average {metric}: {np.mean([m[metric] for m in all_metrics]):.4f}")


if __name__ == "__main__":
    main()
