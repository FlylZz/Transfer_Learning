"""
训练器模块 — 封装完整的训练循环，集成 TensorBoard 日志 + 混合精度训练 (AMP)
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from rich import print

from utils.logger import Logger


class Trainer:
    """
    通用训练器，封装训练循环、验证、AMP 混合精度、TensorBoard 日志、模型保存。

    用法:
        trainer = Trainer(model, train_loader, criterion, optimizer, device,
                          config, logger, valid_loader, use_amp=True)
        trainer.train()
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        criterion: nn.Module,
        optimizer,
        device: torch.device,
        config,
        logger: Logger = None,
        valid_loader=None,
        tokenizer=None,
        use_amp: bool = True,
    ):
        self.model = model
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.cfg = config
        self.logger = logger
        self.tokenizer = tokenizer

        # ---- AMP (混合精度) ----
        # 仅 CUDA 设备支持，CPU 上自动退化为普通精度
        self.use_amp = use_amp and (device.type == "cuda")
        self.scaler = GradScaler(enabled=self.use_amp)

        # 确保保存目录存在
        os.makedirs(self.cfg.training.save_dir, exist_ok=True)

        # 记录最佳指标
        self.best_acc = 0.0
        self.best_loss = float("inf")
        self.global_step = 0  # 全局步数计数器（TensorBoard x 轴）

        # ---- 早停 ----
        self.patience = getattr(self.cfg.training, "early_stopping_patience", 0)
        self.no_improve_epochs = 0
        self.stopped_early = False

        # ---- 速度对比 ----
        self.epoch_times = []  # 每轮耗时，用于计算加速比

    @torch.no_grad()
    def validate(self, epoch_idx: int) -> dict:
        """在验证集上评估，返回 {loss, acc}"""
        if self.valid_loader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for input_ids, token_type_ids, attention_mask, labels in tqdm(
            self.valid_loader, desc=f"Valid Epoch {epoch_idx + 1}", leave=False
        ):
            input_ids = input_ids.to(self.device)
            token_type_ids = token_type_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            labels = labels.to(self.device)

            # 验证时也使用 autocast 加速前向传播
            with autocast(enabled=self.use_amp):
                outputs = self.model(input_ids, token_type_ids, attention_mask)
                loss = self.criterion(outputs, labels)

            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += len(labels)

        avg_loss = total_loss / len(self.valid_loader)
        avg_acc = total_correct / total_samples
        return {"loss": avg_loss, "acc": avg_acc}

    def train_epoch(self, epoch_idx: int) -> dict:
        """训练一个 epoch，返回 {loss, acc, time}"""
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        start_time = time.time()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch_idx + 1}")
        for step, (input_ids, token_type_ids, attention_mask, labels) in enumerate(pbar, start=1):
            self.global_step += 1

            # ---- 数据移动到设备 ----
            input_ids = input_ids.to(self.device)
            token_type_ids = token_type_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            labels = labels.to(self.device)

            # ---- 前向传播（autocast 自动选择 float16 加速） ----
            with autocast(enabled=self.use_amp):
                outputs = self.model(input_ids, token_type_ids, attention_mask)
                loss = self.criterion(outputs, labels)

            # ---- 反向传播（GradScaler 防止 float16 梯度下溢） ----
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # ---- 统计 ----
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += len(labels)

            # ---- TensorBoard: 每个 step 记录 loss ----
            if self.logger:
                self.logger.log_scalar("train/step_loss", loss.item(), self.global_step)

            # ---- 进度条显示 ----
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{total_correct / total_samples:.4f}",
            })

            # ---- 日志打印 ----
            if step % self.cfg.training.log_interval == 0:
                elapsed = time.time() - start_time
                acc = total_correct / total_samples
                msg = (
                    f"  [Epoch {epoch_idx + 1}/{self.cfg.training.epochs}] "
                    f"Step {step:4d} | Loss: {loss.item():.4f} | "
                    f"Acc: {acc:.4f} | Time: {elapsed:.1f}s"
                )
                print(msg)
                if self.logger:
                    self.logger.file_logger.info(msg)

        avg_loss = total_loss / len(self.train_loader)
        avg_acc = total_correct / total_samples
        elapsed = time.time() - start_time
        self.epoch_times.append(elapsed)

        msg = (
            f"\n[bold green]Epoch {epoch_idx + 1} 完成[/bold green] | "
            f"Avg Loss: {avg_loss:.4f} | Avg Acc: {avg_acc:.4f} | "
            f"耗时: {elapsed:.1f}s\n"
        )
        print(msg)
        if self.logger:
            self.logger.file_logger.info(msg)
        return {"loss": avg_loss, "acc": avg_acc, "time": elapsed}

    def train(self):
        """完整训练流程，每个 epoch 后自动验证"""
        self._print_header()

        for epoch_idx in range(self.cfg.training.epochs):
            # ---- 训练 ----
            train_metrics = self.train_epoch(epoch_idx)

            # ---- TensorBoard: epoch 级训练指标 ----
            if self.logger:
                self.logger.log_scalar("train/loss", train_metrics["loss"], epoch_idx + 1)
                self.logger.log_scalar("train/acc", train_metrics["acc"], epoch_idx + 1)
                if self.device.type == "cuda":
                    self.logger.log_scalar("speed/epoch_time_s", train_metrics["time"], epoch_idx + 1)

            # ---- 验证 ----
            if self.valid_loader:
                valid_metrics = self.validate(epoch_idx)
                print(
                    f"  [bold cyan]验证集[/bold cyan] | "
                    f"Loss: {valid_metrics['loss']:.4f} | Acc: {valid_metrics['acc']:.4f}\n"
                )

                # ---- TensorBoard: 验证指标 + 对比图 ----
                if self.logger:
                    self.logger.log_scalar("valid/loss", valid_metrics["loss"], epoch_idx + 1)
                    self.logger.log_scalar("valid/acc", valid_metrics["acc"], epoch_idx + 1)
                    self.logger.log_scalars(
                        "compare/loss",
                        {"train": train_metrics["loss"], "valid": valid_metrics["loss"]},
                        epoch_idx + 1,
                    )
                    self.logger.log_scalars(
                        "compare/acc",
                        {"train": train_metrics["acc"], "valid": valid_metrics["acc"]},
                        epoch_idx + 1,
                    )

                # ---- 保存最佳模型 + 早停判断 ----
                if valid_metrics["acc"] > self.best_acc:
                    self.best_acc = valid_metrics["acc"]
                    self.no_improve_epochs = 0
                    best_path = os.path.join(self.cfg.training.save_dir, "best_model.pth")
                    torch.save(self.model.state_dict(), best_path)
                    print(f"  [bold yellow]🏆 最佳模型已保存 (Acc: {self.best_acc:.4f})[/bold yellow]\n")
                else:
                    self.no_improve_epochs += 1
                    if self.patience > 0 and self.no_improve_epochs >= self.patience:
                        print(f"  [bold yellow]⏹ 早停触发 (连续 {self.patience} 轮无提升)[/bold yellow]\n")
                        self.stopped_early = True
                        break

            # ---- 保存每轮模型 ----
            ckpt_path = os.path.join(
                self.cfg.training.save_dir,
                f"{self.cfg.model.model_type}_epoch_{epoch_idx + 1}.pth"
            )
            torch.save(self.model.state_dict(), ckpt_path)
            print(f"  [bold yellow]模型已保存至: {ckpt_path}[/bold yellow]\n")

        # ---- 训练结束 ----
        self._print_summary()

    def _print_header(self):
        """打印训练配置头信息"""
        header_width = 55
        print(f"\n[bold cyan]{'='*header_width}[/bold cyan]")
        print(f"[bold cyan]  开始训练 — {self.cfg.model.model_type.upper()}[/bold cyan]")
        print(f"[bold cyan]{'='*header_width}[/bold cyan]")
        print(f"  设备: {self.device}")
        print(f"  模型: {self.cfg.model.model_type}")
        print(f"  轮数: {self.cfg.training.epochs}")
        print(f"  批次大小: {self.cfg.training.batch_size}")
        print(f"  学习率: {self.cfg.training.learning_rate}")
        print(f"  模型保存目录: {self.cfg.training.save_dir}")
        if self.valid_loader:
            print(f"  验证集: 启用 (每轮后评估)")
            if self.patience > 0:
                print(f"  早停: 启用 (patience={self.patience})")
        if self.use_amp:
            print(f"  [bold magenta]AMP 混合精度: 启用 (float16 加速)[/bold magenta]")
        else:
            if self.device.type == "cuda":
                print(f"  AMP 混合精度: 未启用")
            else:
                print(f"  AMP 混合精度: 不可用 (仅支持 CUDA GPU)")
        if self.logger:
            print(f"  TensorBoard: {self.logger.log_dir}")
        print(f"[bold cyan]{'='*header_width}[/bold cyan]\n")

    def _print_summary(self):
        """打印训练结束汇总"""
        total_time = sum(self.epoch_times)
        avg_time = total_time / len(self.epoch_times) if self.epoch_times else 0
        summary_width = 55
        print(f"[bold green]{'='*summary_width}[/bold green]")

        if self.valid_loader:
            stop_reason = "早停" if self.stopped_early else "正常结束"
            print(f"[bold green]训练{stop_reason}! 最佳验证 Acc: {self.best_acc:.4f}[/bold green]")
        else:
            best_path = os.path.join(self.cfg.training.save_dir, "best_model.pth")
            torch.save(self.model.state_dict(), best_path)
            print(f"[bold green]训练完成! 最佳模型保存至: {best_path}[/bold green]")

        print(f"  完成轮数: {len(self.epoch_times)}/{self.cfg.training.epochs}")
        print(f"  总耗时: {total_time:.1f}s ({total_time/60:.1f}min)")
        print(f"  每轮平均: {avg_time:.1f}s")
        if self.use_amp:
            print(f"  [bold magenta]AMP 混合精度: 已启用[/bold magenta]")
        print(f"[bold green]{'='*summary_width}[/bold green]")
