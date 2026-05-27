"""
模型定义模块 — 基于 BERT 的文本分类器
"""
import torch
import torch.nn as nn


class BertClassifier(nn.Module):
    """
    BERT + 线性分类头，用于文本分类任务。

    参数:
        pretrained_model: 预训练的 BERT 模型 (BertModel)
        num_classes:      分类类别数 (默认: 2)
        hidden_size:      BERT 隐藏层维度 (默认: 768)
        freeze_bert:      是否冻结 BERT 参数 (默认: True)
    """

    def __init__(self, pretrained_model, num_classes=2, hidden_size=768, freeze_bert=True):
        super().__init__()
        self.bert = pretrained_model
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.freeze_bert = freeze_bert

        # 冻结 BERT 参数
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

    def forward(self, input_ids, token_type_ids, attention_mask):
        """
        前向传播。

        参数:
            input_ids:      文本数字编码  [batch_size, max_len]
            token_type_ids: 句子类型标记  [batch_size, max_len]
            attention_mask: 注意力掩码    [batch_size, max_len]

        返回:
            logits: 分类结果 [batch_size, num_classes]
        """
        if self.freeze_bert:
            with torch.no_grad():
                outputs = self.bert(
                    input_ids=input_ids,
                    token_type_ids=token_type_ids,
                    attention_mask=attention_mask,
                )
        else:
            outputs = self.bert(
                input_ids=input_ids,
                token_type_ids=token_type_ids,
                attention_mask=attention_mask,
            )

        logits = self.classifier(outputs.pooler_output)
        return logits
