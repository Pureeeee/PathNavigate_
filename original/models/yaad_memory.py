"""
MIRAS-Yaad Neural Memory Module
================================
核心组件: 用 Huber Loss 驱动的测试时记忆 MLP。
惊讶度 = 梯度的 Frobenius 范数。

修复记录:
  [FIX-1] 消除 compute_surprise + _gradient_step 的重复前向传播
          → 新增 compute_and_update() 一次前向完成计算+更新
  [FIX-2] ReLU → GELU (更符合 Titans/MIRAS 原文)
  [FIX-3] 增加 gradient clipping 防止单个异常 patch 导致记忆崩溃
  [FIX-4] 增加 surprise_scores 记录用于后续分析/可视化
  [FIX-5] Plan B: reverse_update 模式 — 仅从低惊讶度 (正常组织) 学习,
          避免高惊讶度 patch 覆盖正常 baseline 导致灾难性遗忘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class YaadMemory(nn.Module):
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 2,
        lr: float = 0.05,
        huber_delta: float = 1.0,
        forget_alpha: float = 0.999,
        grad_clip: float = 5.0,         # [FIX-3] 梯度裁剪上限
        warmup_steps: int = 100,
        threshold_std_scale: float = 1.0,  # θ = mean + scale * std
        reverse_update: bool = False,  # [FIX-5] Plan B: 只从低惊讶度学习
    ):
        super().__init__()

        # ---- 构建 MLP 记忆网络 ----
        layers = []
        for i in range(num_layers):
            in_d = input_dim if i == 0 else hidden_dim
            out_d = input_dim if i == num_layers - 1 else hidden_dim
            layers.append(nn.Linear(in_d, out_d))
            if i < num_layers - 1:
                layers.append(nn.GELU())   # [FIX-2] GELU 替代 ReLU
        self.memory_mlp = nn.Sequential(*layers)

        # ---- 超参数 ----
        self.lr = lr
        self.huber_delta = huber_delta
        self.forget_alpha = forget_alpha
        self.grad_clip = grad_clip
        self.warmup_steps = warmup_steps
        self.threshold_std_scale = threshold_std_scale
        self.reverse_update = reverse_update

        # ---- 运行时状态 ----
        self.surprise_threshold = None
        self.surprise_history: list = []
        self.step_count: int = 0

    # ------------------------------------------------------------------
    #  核心方法: 一次前向同时完成惊讶度计算 + 记忆更新
    # ------------------------------------------------------------------
    def compute_and_update(self, feature: torch.Tensor) -> float:
        """
        [FIX-1] 合并 compute_surprise + update_memory 为单次前向传播。
        
        之前的流程:
          surprise = compute_surprise(feat)   # 前向+反向 #1
          update_memory(feat, surprise)        # 前向+反向 #2 (重复!)
        
        现在:
          surprise = compute_and_update(feat)  # 前向+反向 仅一次
        
        Args:
            feature: shape (D,), 单个 patch 的 CONCH 特征
        Returns:
            surprise: float, 惊讶度分数
        """
        feature = feature.detach()
        self.step_count += 1

        # ---- 前向 + 反向 (仅一次) ----
        self.memory_mlp.zero_grad()
        prediction = self.memory_mlp(feature)
        loss = F.huber_loss(prediction, feature, delta=self.huber_delta, reduction="mean")
        loss.backward()

        # ---- 计算惊讶度 = ||grad||_F ----
        total_grad_norm_sq = 0.0
        for p in self.memory_mlp.parameters():
            if p.grad is not None:
                total_grad_norm_sq += p.grad.data.norm(2).item() ** 2
        surprise = total_grad_norm_sq ** 0.5

        # ---- 记录历史 ----
        self.surprise_history.append(surprise)

        # ---- 自适应阈值校准 ----
        if self.surprise_threshold is None and self.step_count >= self.warmup_steps:
            self._calibrate_threshold()

        # ---- 根据惊讶度决定: 写入 or 遗忘 ----
        if self.reverse_update:
            # [FIX-5] Plan B: 低惊讶度 → 更新记忆 (巩固正常 baseline)
            #                 高惊讶度 → 不更新 (异常组织不覆盖正常记忆)
            if self.surprise_threshold is not None and surprise <= self.surprise_threshold:
                self._apply_gradient_step()
            elif self.surprise_threshold is None:
                # warmup 阶段: 所有 patch 都更新 (建立初始记忆)
                self._apply_gradient_step()
            # 高惊讶度: 什么都不做, 保持记忆不变
        else:
            # 原始逻辑: 高惊讶度 → 写入, 低惊讶度 → 遗忘
            if self.surprise_threshold is None or surprise > self.surprise_threshold:
                self._apply_gradient_step()
            else:
                self._apply_forget()

        return surprise

    # ------------------------------------------------------------------
    #  兼容旧接口 (如果你已有调用 compute_surprise 的代码)
    # ------------------------------------------------------------------
    def compute_surprise(self, feature: torch.Tensor) -> float:
        """计算惊讶度但不更新记忆 (用于独立查询)"""
        feature = feature.detach()
        self.memory_mlp.zero_grad()
        prediction = self.memory_mlp(feature)
        loss = F.huber_loss(prediction, feature, delta=self.huber_delta, reduction="mean")
        loss.backward()

        total_grad_norm_sq = 0.0
        for p in self.memory_mlp.parameters():
            if p.grad is not None:
                total_grad_norm_sq += p.grad.data.norm(2).item() ** 2
        return total_grad_norm_sq ** 0.5

    def update_memory(self, feature: torch.Tensor, surprise: float) -> bool:
        """根据惊讶度更新记忆 (兼容旧接口, 会重新计算梯度)"""
        if self.surprise_threshold is None or surprise > self.surprise_threshold:
            self._gradient_step_full(feature)
            return True
        else:
            self._apply_forget()
            return False

    # ------------------------------------------------------------------
    #  内部方法
    # ------------------------------------------------------------------
    def _apply_gradient_step(self):
        """用当前已计算好的 .grad 做一步 SGD (不重新前向)"""
        with torch.no_grad():
            for p in self.memory_mlp.parameters():
                if p.grad is not None:
                    # [FIX-3] 梯度裁剪
                    grad = p.grad.data
                    grad_norm = grad.norm(2)
                    if grad_norm > self.grad_clip:
                        grad = grad * (self.grad_clip / grad_norm)
                    p.data -= self.lr * grad

    def _gradient_step_full(self, feature: torch.Tensor):
        """完整的前向+反向+更新 (兼容旧接口)"""
        self.memory_mlp.zero_grad()
        feature = feature.detach()
        pred = self.memory_mlp(feature)
        loss = F.huber_loss(pred, feature, delta=self.huber_delta, reduction="mean")
        loss.backward()
        self._apply_gradient_step()

    def _apply_forget(self):
        """遗忘: 权重乘以衰减系数"""
        with torch.no_grad():
            for p in self.memory_mlp.parameters():
                p.data.mul_(self.forget_alpha)

    def _calibrate_threshold(self):
        """θ = mean + scale * std"""
        arr = np.array(self.surprise_history[:self.warmup_steps])
        self.surprise_threshold = float(arr.mean() + self.threshold_std_scale * arr.std())

    def reset(self):
        """新 WSI 开始前重置记忆"""
        for layer in self.memory_mlp:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        self.surprise_threshold = None
        self.surprise_history = []
        self.step_count = 0

    def get_stats(self) -> dict:
        """获取当前记忆状态统计 (用于调试/日志)"""
        if not self.surprise_history:
            return {"count": 0}
        arr = np.array(self.surprise_history)
        high_count = int((arr > self.surprise_threshold).sum()) if self.surprise_threshold else 0
        return {
            "count": len(arr),
            "threshold": self.surprise_threshold,
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "max": float(arr.max()),
            "high_surprise_ratio": high_count / len(arr) if len(arr) > 0 else 0,
        }
