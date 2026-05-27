"""
配置管理模块 — 支持 yaml 配置文件 + 命令行参数覆盖
"""
import yaml
import argparse
import os
from typing import Any, Dict, Optional

# NOTE: torch 在此处不导入，改为在函数内延迟导入，
# 以避免与 pyarrow/datasets 的 C++ DLL 加载顺序冲突 (Windows ACCESS_VIOLATION)
# 调用方务必确保 datasets(pyarrow) 先于 torch 被导入


class Config:
    """
    通用配置类，将嵌套字典转为可通过属性访问的对象。
    用法:
        config = Config.from_yaml('config/default.yaml')
        print(config.model.pretrained_path)   # 嵌套访问
    """

    def __init__(self, config_dict: Dict[str, Any]):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def to_dict(self) -> Dict[str, Any]:
        """将 Config 对象递归转换回字典"""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

    def __repr__(self) -> str:
        return f"Config({self.to_dict()})"

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """从 yaml 文件加载配置"""
        with open(yaml_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        return cls(config_dict)

    @classmethod
    def from_args(cls, yaml_path: Optional[str] = None) -> "Config":
        """
        从 yaml 文件加载配置，并允许命令行参数覆盖。
        优先级: 命令行参数 > yaml 配置文件
        """
        # ---------- 确定配置文件路径 ----------
        if yaml_path is None:
            yaml_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "..", "config", "default.yaml"
            )
        yaml_path = os.path.normpath(yaml_path)

        # ---------- 先加载 yaml ----------
        config = cls.from_yaml(yaml_path)

        # ---------- 命令行参数解析 ----------
        parser = argparse.ArgumentParser(
            description="BERT 中文文本分类 — 训练 & 评估"
        )
        parser.add_argument(
            "--config", type=str, default=yaml_path,
            help="配置文件路径 (默认: config/default.yaml)"
        )
        parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
        parser.add_argument("--batch_size", type=int, default=None, help="批次大小")
        parser.add_argument("--learning_rate", type=float, default=None, help="学习率")
        parser.add_argument("--max_length", type=int, default=None, help="最大序列长度")
        parser.add_argument("--freeze_bert", type=lambda x: x.lower() == "true" if isinstance(x, str) else x,
                            default=None, help="是否冻结 BERT")
        parser.add_argument("--device", type=str, default=None, help="设备 (auto/cuda/cpu)")
        parser.add_argument("--amp", dest="use_amp",
                            type=lambda x: x.lower() in ("true", "1", "yes") if isinstance(x, str) else bool(x),
                            default=None, help="是否启用 AMP 混合精度训练")
        parser.add_argument("--model_type", type=str, default=None,
                            choices=["bert", "bilstm"], help="模型类型")
        parser.add_argument("--layerwise_lr", dest="layerwise_lr",
                            type=lambda x: x.lower() == "true" if isinstance(x, str) else x,
                            default=None, help="是否启用分层学习率")
        parser.add_argument("--model_path", type=str, default=None,
                            help="模型权重路径（评估时使用）")

        args = parser.parse_args()

        # ---------- 命令行覆盖 ----------
        if args.epochs is not None:
            config.training.epochs = args.epochs
        if args.batch_size is not None:
            config.training.batch_size = args.batch_size
            config.evaluation.batch_size = args.batch_size
        if args.learning_rate is not None:
            config.training.learning_rate = args.learning_rate
        if args.max_length is not None:
            config.data.max_length = args.max_length
        if args.freeze_bert is not None:
            config.model.freeze_bert = args.freeze_bert
        if args.device is not None:
            config.system.device = args.device
        if args.use_amp is not None:
            config.training.use_amp = args.use_amp
        if args.model_type is not None:
            config.model.model_type = args.model_type
        if args.layerwise_lr is not None:
            config.model.layerwise_lr = args.layerwise_lr
        if args.model_path is not None:
            config.evaluation.model_path = args.model_path

        return config


def resolve_device(device_str: str):
    """将配置中的设备字符串转为 torch.device 对象"""
    import torch
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def set_seed(seed: int):
    """固定随机种子，保证实验可复现"""
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
