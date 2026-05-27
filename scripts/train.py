"""
训练入口脚本 — 支持多模型 (BERT / BiLSTM+Attention)
用法:
    python scripts/train.py                                          # BERT 默认配置
    python scripts/train.py --model_type bilstm                      # BiLSTM 基线
    python scripts/train.py --freeze_bert false --layerwise_lr true  # BERT 分层学习率
"""
import sys
import os

# 将项目根目录加入 sys.path，确保模块导入正常
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# IMPORTANT: datasets/pyarrow 必须在 torch 之前导入，否则 pyarrow C++ 库与 CUDA DLL 冲突
# data_utils 导入 datasets（pyarrow）-> 必须先于 config（其内部 import torch）
from utils.data_utils import create_dataloader
from utils.config import Config, resolve_device, set_seed
from utils.logger import Logger

import torch
import torch.nn as nn
import torch.optim as optim
from transformers import BertTokenizer, BertModel

from models.classifier import BertClassifier
from models.bilstm import BiLSTMAttention
from trainers.trainer import Trainer


def build_model(config, tokenizer, device):
    """模型工厂：根据配置创建对应模型"""
    cfg_m = config.model
    model_type = cfg_m.model_type

    if model_type == "bert":
        logger.info(f"加载预训练模型: {cfg_m.pretrained_path}")
        pretrained_bert = BertModel.from_pretrained(cfg_m.pretrained_path)
        pretrained_bert = pretrained_bert.to(device)
        model = BertClassifier(
            pretrained_model=pretrained_bert,
            num_classes=cfg_m.num_classes,
            hidden_size=cfg_m.hidden_size,
            freeze_bert=cfg_m.freeze_bert,
        )

    elif model_type == "bilstm":
        logger.info("创建 BiLSTM+Attention 模型 (词表大小: {})".format(cfg_m.vocab_size))
        model = BiLSTMAttention(
            vocab_size=cfg_m.vocab_size,
            embed_dim=cfg_m.embed_dim,
            num_classes=cfg_m.num_classes,
        )

    else:
        raise ValueError(f"未知模型类型: {model_type}，可选: bert / bilstm")

    return model.to(device)


def build_optimizer(model, config):
    """
    构建优化器。BERT 分层学习率时，按层分配不同 lr。
    分层策略: BERT 底层小 lr，顶层大 lr，分类头最大 lr。
    """
    cfg_m = config.model
    cfg_t = config.training

    if cfg_m.model_type == "bert" and not cfg_m.freeze_bert and cfg_m.layerwise_lr:
        # ---- 分层学习率 ----
        bert_layers = list(model.bert.encoder.layer)
        num_layers = len(bert_layers)
        mid = num_layers // 2

        param_groups = [
            # BERT 底层 (0 ~ mid-1): 小学习率
            {
                "params": [p for layer in bert_layers[:mid] for p in layer.parameters()],
                "lr": cfg_m.lr_bert_base,
            },
            # BERT 顶层 (mid ~ end): 中等学习率
            {
                "params": [p for layer in bert_layers[mid:] for p in layer.parameters()],
                "lr": cfg_m.lr_bert_top,
            },
            # BERT embedding + pooler
            {
                "params": list(model.bert.embeddings.parameters()) +
                          list(model.bert.pooler.parameters()),
                "lr": cfg_m.lr_bert_base,
            },
            # 分类头: 最大学习率
            {
                "params": model.classifier.parameters(),
                "lr": cfg_m.lr_classifier,
            },
        ]
        logger.info(f"分层学习率: BERT底层={cfg_m.lr_bert_base}, BERT顶层={cfg_m.lr_bert_top}, 分类头={cfg_m.lr_classifier}")
        return optim.Adam(param_groups, weight_decay=cfg_t.weight_decay)
    else:
        # ---- 统一学习率 ----
        return optim.Adam(
            model.parameters(),
            lr=cfg_t.learning_rate,
            weight_decay=cfg_t.weight_decay,
        )


def main():
    # ---- 1. 加载配置 ----
    config = Config.from_args()
    cfg_model = config.model
    cfg_data = config.data
    cfg_train = config.training
    cfg_sys = config.system
    cfg_viz = config.visualization

    # ---- 2. 设置随机种子 ----
    set_seed(cfg_sys.seed)

    # ---- 3. 设备 ----
    device = resolve_device(cfg_sys.device)
    print(f"[bold blue]使用设备: {device}[/bold blue]")

    # ---- 4. 初始化 Logger ----
    global logger
    logger = Logger(
        log_dir=cfg_viz.log_dir,
        use_tensorboard=cfg_viz.use_tensorboard,
    )

    # ---- 5. 加载分词器 (所有模型共用 BERT tokenizer) ----
    logger.info(f"加载分词器: {cfg_model.pretrained_path}")
    tokenizer = BertTokenizer.from_pretrained(cfg_model.pretrained_path)

    # ---- 6. 创建模型 ----
    model = build_model(config, tokenizer, device)
    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ---- 7. 创建 DataLoader ----
    train_loader = create_dataloader(
        data_path=cfg_data.train_path,
        tokenizer=tokenizer,
        batch_size=cfg_train.batch_size,
        max_length=cfg_data.max_length,
        shuffle=cfg_train.shuffle,
        drop_last=cfg_train.drop_last,
    )
    logger.info(f"训练集批次数: {len(train_loader)}")

    valid_loader = create_dataloader(
        data_path=cfg_data.valid_path,
        tokenizer=tokenizer,
        batch_size=cfg_train.batch_size,
        max_length=cfg_data.max_length,
        shuffle=False,
        drop_last=False,
    )
    logger.info(f"验证集批次数: {len(valid_loader)}")

    # ---- 8. 损失函数 & 优化器 ----
    criterion = nn.CrossEntropyLoss(reduction="mean")
    optimizer = build_optimizer(model, config)

    # ---- 9. 创建 Trainer 并开始训练 ----
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        config=config,
        logger=logger,
        valid_loader=valid_loader,
        tokenizer=tokenizer,
        use_amp=cfg_train.use_amp,
    )
    trainer.train()

    # ---- 10. 关闭 Logger ----
    logger.close()


if __name__ == "__main__":
    main()
