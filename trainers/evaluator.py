"""
评估器模块 — 模型评估、混淆矩阵
"""
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from rich import print
from transformers import BertTokenizer
from sklearn.metrics import confusion_matrix, classification_report


def evaluate(
    model: nn.Module,
    dataloader,
    device: torch.device,
    tokenizer: BertTokenizer = None,
    verbose: bool = True,
    return_preds: bool = False,
):
    """
    在给定数据集上评估模型性能。

    参数:
        model:       待评估模型
        dataloader:  数据加载器
        device:      计算设备
        tokenizer:   分词器（用于解码文本展示，可选）
        verbose:     是否打印详细信息
        return_preds:是否返回所有预测值和标签（用于混淆矩阵）

    返回:
        (准确率, 正确数, 总样本数)
        如果 return_preds=True，额外返回 (all_preds, all_labels)
    """
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc="Evaluating")
    for step, (input_ids, token_type_ids, attention_mask, labels) in enumerate(pbar, start=1):
        # ---- 数据移动到设备 ----
        input_ids = input_ids.to(device)
        token_type_ids = token_type_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        # ---- 前向传播（不计算梯度） ----
        with torch.no_grad():
            outputs = model(input_ids, token_type_ids, attention_mask)
            preds = torch.argmax(outputs, dim=1)

        # ---- 统计 ----
        correct += (preds == labels).sum().item()
        total += len(labels)

        if return_preds:
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        # ---- 进度条 ----
        pbar.set_postfix({"acc": f"{correct / total:.4f}"})

        # ---- 详细日志 ----
        if verbose and step % 20 == 0:
            print(f"  [Step {step:4d}] Acc: {correct / total:.4f}")

            if tokenizer is not None:
                text = tokenizer.decode(
                    input_ids[0],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )
                print(f"    样本: {text[:80]}...")
                print(f"    预测: {preds[0].item()}, 真实: {labels[0].item()}")

    acc = correct / total
    print(f"\n[bold green]评估完成[/bold green] | "
          f"正确: {correct}/{total} | Acc: {acc:.4f}")

    # ---- 分类报告 ----
    if return_preds:
        cm = confusion_matrix(all_labels, all_preds)
        report = classification_report(
            all_labels, all_preds,
            target_names=["差评", "好评"],
            digits=4,
        )
        print(f"\n[bold cyan]混淆矩阵:[/bold cyan]\n{cm}")
        print(f"\n[bold cyan]分类报告:[/bold cyan]\n{report}")
        return acc, correct, total, np.array(all_preds), np.array(all_labels)

    return acc, correct, total
