"""
数据处理模块 — 数据整理、DataLoader 创建
"""
# IMPORTANT: datasets 必须在 torch 之前导入，否则 pyarrow 的 C++ 库会与 CUDA DLL 冲突导致 ACCESS_VIOLATION
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import BertTokenizer


class DataCollator:
    """
    批次数据整理器，将原始样本列表转为模型输入张量。
    替代原来的 collate_fn1 函数。
    """

    def __init__(self, tokenizer: BertTokenizer, max_length: int = 300):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, data):
        # 1. 提取文本和标签
        sents = [item["text"] for item in data]
        labels = [item["label"] for item in data]

        # 2. 批量编码（直接调用 tokenizer）
        inputs = self.tokenizer(
            sents,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        # 3. 提取编码结果
        input_ids = inputs["input_ids"]
        token_type_ids = inputs["token_type_ids"]
        attention_mask = inputs["attention_mask"]

        # 4. 标签转张量
        import torch  # 延迟导入，避免与 pyarrow/CUDA DLL 初始化顺序冲突
        labels = torch.LongTensor(labels)

        return input_ids, token_type_ids, attention_mask, labels


def create_dataloader(
    data_path: str,
    tokenizer: BertTokenizer,
    batch_size: int = 8,
    max_length: int = 300,
    shuffle: bool = True,
    drop_last: bool = True,
):
    """
    从 CSV 文件创建 DataLoader。

    参数:
        data_path:   CSV 数据文件路径
        tokenizer:   BERT 分词器
        batch_size:  批次大小
        max_length:  最大序列长度
        shuffle:     是否打乱
        drop_last:   是否丢弃最后不完整批次
    """
    dataset = load_dataset(path="csv", data_files=data_path, split="train")
    collator = DataCollator(tokenizer, max_length)
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        collate_fn=collator,
    )
