"""Inference-only copy of lstm-mha-ten.py. No training or evaluation jobs."""
import torch
import torch.nn as nn
import torch.nn.functional as F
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


# LSTM + 多头注意力模型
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

