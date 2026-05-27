"""
评估入口脚本
用法:
    python scripts/evaluate.py                                   # 使用默认配置
    python scripts/evaluate.py --model_path ./checkpoints/best_model.pth
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# IMPORTANT: datasets/pyarrow 必须在 torch 之前导入，否则 pyarrow C++ 库与 CUDA DLL 冲突
# data_utils 导入 datasets（pyarrow）-> 必须先于 config（其内部可能触发 torch）
from utils.data_utils import create_dataloader
from utils.config import Config, resolve_device, set_seed
from utils.logger import Logger

import numpy as np
import torch
from transformers import BertTokenizer, BertModel

from models.classifier import BertClassifier
from models.bilstm import BiLSTMAttention
from trainers.evaluator import evaluate


def main():
    # ---- 1. 加载配置 ----
    config = Config.from_args()
    cfg_model = config.model
    cfg_data = config.data
    cfg_eval = config.evaluation
    cfg_viz = config.visualization
    cfg_sys = config.system

    # ---- 2. 设置随机种子 ----
    set_seed(cfg_sys.seed)

    # ---- 3. 设备 ----
    device = resolve_device(cfg_sys.device)
    print(f"[bold blue]使用设备: {device}[/bold blue]")

    # ---- 4. 初始化 Logger ----
    logger = Logger(
        log_dir=cfg_viz.log_dir,
        use_tensorboard=cfg_viz.use_tensorboard,
    )

    # ---- 5. 加载分词器 ----
    tokenizer = BertTokenizer.from_pretrained(cfg_model.pretrained_path)

    # ---- 6. 创建模型并加载权重 ----
    model_type = cfg_model.model_type
    model_path = cfg_eval.model_path

    if model_type == "bert":
        pretrained_bert = BertModel.from_pretrained(cfg_model.pretrained_path)
        pretrained_bert = pretrained_bert.to(device)
        model = BertClassifier(
            pretrained_model=pretrained_bert,
            num_classes=cfg_model.num_classes,
            hidden_size=cfg_model.hidden_size,
            freeze_bert=cfg_model.freeze_bert,
        )
    elif model_type == "bilstm":
        model = BiLSTMAttention(
            vocab_size=cfg_model.vocab_size,
            embed_dim=cfg_model.embed_dim,
            num_classes=cfg_model.num_classes,
        )
    else:
        raise ValueError(f"未知模型类型: {model_type}")

    model = model.to(device)

    logger.info(f"加载模型权重: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ---- 7. 创建 DataLoader ----
    test_loader = create_dataloader(
        data_path=cfg_data.test_path,
        tokenizer=tokenizer,
        batch_size=cfg_eval.batch_size,
        max_length=cfg_data.max_length,
        shuffle=False,
        drop_last=False,
    )
    logger.info(f"测试集批次数: {len(test_loader)}")

    # ---- 8. 评估（返回预测值用于混淆矩阵） ----
    acc, correct, total, all_preds, all_labels = evaluate(
        model, test_loader, device,
        tokenizer=tokenizer,
        verbose=True,
        return_preds=True,
    )

    # ---- 9. TensorBoard: 混淆矩阵 ----
    if cfg_viz.log_confusion_matrix:
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(all_labels, all_preds)
        logger.log_confusion_matrix(
            cm=cm,
            class_names=["差评", "好评"],
            step=0,
            tag=f"test/{model_type}/confusion_matrix",
        )
        logger.info(f"混淆矩阵已记录到 TensorBoard")

    logger.close()


if __name__ == "__main__":
    main()
