import math
from typing import List, Optional, Union
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

"""
CosPar v2.0.0 (CosineAnnealingWarmPartialRestarts) 261222 コスパ(日本語読み)
最後のサイクルのみ通常のコサインカーブ(0まで減衰)、
それ以外のサイクルは指定した最低値(min_lr_rate)までの減衰に制限するリスタートスケジューラ
デフォルトでは、中間サイクルを 1/3(0.3) まで減衰させる (ユーザー指定で0.0～1.0に調整可)
param_groups ごとの異なる base_lr (LoRA+ 等) 対応(必要に応じ min_lr_rate 対応)
"""

# usage：
# --lr_scheduler_type=scheduler.cospar.CosPar --lr_scheduler_args "min_lr_rate=0.5"
# Note：Specify warmup_steps.
# (0 disables it; values ≤ 1.0 are treated as a proportion, while values > 1.0 are treated as an absolute number of steps).
# 備考：warmup_steps 指定 (0は無効、1.0以下は割合、1.0以上はstep数)

class CosPar(LRScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        num_warmup_steps: Union[int, float] = 0,  # 0: 無効, (0, 1.0]: 割合, >1.0: ステップ数
        num_training_steps: int = 100,            # 総ステップ数
        num_cycles: int = 3,                      # サイクル回数 (1以上)
        min_lr_rate: float = 0.3,                 # 最終サイクル以外での最低学習率倍率 (0.0 〜 1.0)
        min_lr_rates: Optional[List[float]] = None,  # param_group ごとに個別指定する場合のリスト
        last_epoch: int = -1,
    ):
        if num_training_steps < 1:
            raise ValueError(f"num_training_steps must be >= 1, got {num_training_steps}")
        if num_cycles < 1:
            raise ValueError(f"num_cycles must be >= 1, got {num_cycles}")

        self.num_training_steps = int(num_training_steps)
        self.num_cycles = int(num_cycles)

        # ウォームアップステップ数の解決
        if num_warmup_steps <= 0:
            self.num_warmup_steps = 0
        elif num_warmup_steps <= 1.0:
            self.num_warmup_steps = int(self.num_training_steps * float(num_warmup_steps))
        else:
            self.num_warmup_steps = int(num_warmup_steps)

        # optimizer の param_groups 数に合わせた min_lr_rate 配列を構築
        num_groups = len(optimizer.param_groups)
        default_rate = max(0.0, min(1.0, float(min_lr_rate)))
        if min_lr_rates is not None:
            if len(min_lr_rates) != num_groups:
                raise ValueError(
                    f"min_lr_rates length ({len(min_lr_rates)}) must match "
                    f"optimizer.param_groups ({num_groups})"
                )
            self.min_lr_rates = [max(0.0, min(1.0, float(r))) for r in min_lr_rates]
        else:
            self.min_lr_rates = [default_rate for _ in range(num_groups)]

        # 後方互換のための属性保持
        self.min_lr_rate = self.min_lr_rates[0] if self.min_lr_rates else default_rate

        super().__init__(optimizer, last_epoch)

    def _compute_multipliers(self, step: int) -> List[float]:
        num_groups = len(self.base_lrs)

        # ウォームアップ期間
        if self.num_warmup_steps > 0 and step < self.num_warmup_steps:
            warmup_factor = float(step) / float(max(1, self.num_warmup_steps))
            return [warmup_factor for _ in range(num_groups)]

        # トレーニング終了後
        if step >= self.num_training_steps:
            return [0.0 for _ in range(num_groups)]

        # ウォームアップ終了後の進捗度 (0.0 〜 1.0)
        remaining_steps = max(1, self.num_training_steps - self.num_warmup_steps)
        progress = float(step - self.num_warmup_steps) / float(remaining_steps)
        progress = max(0.0, min(1.0, progress))

        scaled_progress = float(self.num_cycles) * progress
        # 現在のサイクル番号 (1 〜 num_cycles)
        current_cycle = min(self.num_cycles, max(1, math.ceil(scaled_progress)))
        cycle_progress = scaled_progress % 1.0
        # サイクル境界 (scaled_progress が正の整数のとき cycle_progress が 0.0 になる) の扱い
        if scaled_progress > 0.0 and math.isclose(cycle_progress, 0.0, abs_tol=1e-12):
            # サイクルの終わりか次のサイクルの始まりか: ステップ単位では前半サイクルの終端として扱う
            current_cycle = min(self.num_cycles, max(1, int(round(scaled_progress))))
            cosine_val = 0.0
        else:
            cosine_val = 0.5 * (1.0 + math.cos(math.pi * cycle_progress))

        is_final_cycle = current_cycle == self.num_cycles
        multipliers: List[float] = []

        for idx in range(num_groups):
            if is_final_cycle:
                # 最終サイクル: 0.0 まで減衰
                mult = max(0.0, cosine_val)
            else:
                # 中間サイクル: param_group ごとの min_lr_rate を下限として減衰
                min_rate = self.min_lr_rates[idx]
                mult = min_rate + (1.0 - min_rate) * cosine_val
            multipliers.append(mult)

        return multipliers

    def get_lr(self):
        if not self._get_lr_called_within_step:
            import warnings
            warnings.warn(
                "To get the last learning rate computed by the scheduler, "
                "please use `get_last_lr()`.",
                UserWarning,
            )
        multipliers = self._compute_multipliers(self.last_epoch)
        return [base_lr * mult for base_lr, mult in zip(self.base_lrs, multipliers)]

    def get_closed_form_lr(self):
        multipliers = self._compute_multipliers(self.last_epoch)
        return [base_lr * mult for base_lr, mult in zip(self.base_lrs, multipliers)]