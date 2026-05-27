"""
BiLSTM + Attention 模型 — 双向 LSTM 加注意力池化，用于文本分类基线
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTMAttention(nn.Module):
    """
    BiLSTM + Attention: 双向 LSTM 编码序列，再用注意力机制加权池化后分类。

    参数:
        vocab_size:  词表大小
        embed_dim:   词向量维度
        hidden_dim:  LSTM 隐藏层维度（单向）
        num_classes: 分类类别数
        num_layers:  LSTM 层数
        dropout:     dropout 概率
    """

    def __init__(
        self,
        vocab_size=21128,
        embed_dim=300,
        hidden_dim=256,
        num_classes=2,
        num_layers=2,
        dropout=0.5,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.attn_weight = nn.Linear(hidden_dim * 2, 1)   # 注意力打分
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        """
        input_ids: [batch_size, max_len]
        返回: [batch_size, num_classes]
        """
        # ---- 词嵌入 ----
        x = self.embedding(input_ids)          # [B, L, D]

        # ---- BiLSTM ----
        lstm_out, _ = self.lstm(x)             # [B, L, 2H]

        # ---- 注意力池化 ----
        scores = self.attn_weight(lstm_out)     # [B, L, 1]
        weights = F.softmax(scores, dim=1)      # [B, L, 1]
        x = torch.sum(weights * lstm_out, dim=1)  # [B, 2H]

        # ---- 分类 ----
        x = self.dropout(x)
        return self.fc(x)                      # [B, num_classes]
