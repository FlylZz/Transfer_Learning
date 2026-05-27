"""
日志 & 可视化模块
- 控制台输出: rich.print（彩色）
- 文件日志: Python logging 模块 → .log 文件
- 可视化: TensorBoard SummaryWriter → 训练曲线 / 混淆矩阵

运作原理:
  TensorBoard 通过读取 SummaryWriter 写入的 events 文件来绘制图表。
  每次 Logger.log_scalar() 调用都会写入一个数据点 (step, value)，
  TensorBoard 启动后会实时扫描 events 文件并更新图表。

  启动 TensorBoard:
      tensorboard --logdir=./logs
      浏览器打开 http://localhost:6006 即可看到训练曲线。
"""
import os
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互式后端，避免弹窗
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from rich import print as rprint


class Logger:
    """
    统一日志管理器，同时输出到：
    1. 控制台（rich 彩色输出）
    2. 文件（logging 模块 → .log 文件）
    3. TensorBoard（SummaryWriter → charts/curves）

    用法:
        logger = Logger(log_dir="./logs", use_tensorboard=True)
        logger.log_scalar("train/loss", 0.5, step=100)
        logger.log_confusion_matrix(cm, ["差评", "好评"], step=1)
        logger.close()
    """

    def __init__(self, log_dir: str = "./logs", use_tensorboard: bool = True):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # ---- 1. 文件日志 ----
        self._setup_file_logger(log_dir)

        # ---- 2. TensorBoard ----
        self.use_tb = use_tensorboard
        self.writer = None
        if use_tensorboard:
            tb_dir = os.path.join(log_dir, "tensorboard")
            self.writer = SummaryWriter(log_dir=tb_dir)
            rprint(f"[bold green]TensorBoard 日志目录: {tb_dir}[/bold green]")

    def _setup_file_logger(self, log_dir: str):
        """配置 Python logging 模块，将日志写入文件"""
        self.file_logger = logging.getLogger("BertClassifier")
        self.file_logger.setLevel(logging.INFO)

        # 避免重复添加 handler
        if not self.file_logger.handlers:
            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            file_handler = logging.FileHandler(
                os.path.join(log_dir, "training.log"), encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            self.file_logger.addHandler(file_handler)

    # ==================== Scalar 日志 ====================

    def log_scalar(self, tag: str, value: float, step: int):
        """
        记录标量数据。TensorBoard 中会在 SCALARS 面板展示曲线。

        参数:
            tag:   标签名，如 "train/loss"、"train/acc"
            value: 数值
            step:  当前步数（x 轴）
        """
        if self.writer:
            self.writer.add_scalar(tag, value, step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int):
        """
        在同一图表中对比多条曲线。

        参数:
            main_tag:       主标签，如 "loss_compare"
            tag_scalar_dict: {"train": 0.3, "valid": 0.5}
        """
        if self.writer:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)

    # ==================== 混淆矩阵 ====================

    def log_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: list,
        step: int,
        tag: str = "eval/confusion_matrix",
    ):
        """
        将混淆矩阵绘制为 matplotlib 图并记录到 TensorBoard。

        参数:
            cm:          混淆矩阵 (numpy 2D array)
            class_names: 类别名称列表，如 ["差评", "好评"]
            step:        当前步数
            tag:         图表标签名
        """
        if not self.writer:
            return

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)

        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=class_names,
            yticklabels=class_names,
            ylabel="真实标签",
            xlabel="预测标签",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # 在每个格子里标注数字
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14,
                )

        fig.tight_layout()
        self.writer.add_figure(tag, fig, global_step=step)
        plt.close(fig)

    # ==================== 超参数 ====================

    def log_hparams(self, hparams: dict, metrics: dict):
        """记录超参数和最终指标，方便对比实验"""
        if self.writer:
            self.writer.add_hparams(hparams, metrics)

    # ==================== 文本 ====================

    def log_text(self, tag: str, text: str, step: int):
        """记录文本到 TensorBoard"""
        if self.writer:
            self.writer.add_text(tag, text, step)

    # ==================== 控制台 + 文件 ====================

    def info(self, msg: str):
        """同时输出到控制台和日志文件"""
        rprint(msg)
        self.file_logger.info(msg)

    def warning(self, msg: str):
        rprint(f"[bold yellow]⚠ {msg}[/bold yellow]")
        self.file_logger.warning(msg)

    def error(self, msg: str):
        rprint(f"[bold red]✗ {msg}[/bold red]")
        self.file_logger.error(msg)

    # ==================== 资源释放 ====================

    def close(self):
        """关闭 TensorBoard writer 和文件日志"""
        if self.writer:
            self.writer.close()
        for handler in self.file_logger.handlers:
            handler.close()
