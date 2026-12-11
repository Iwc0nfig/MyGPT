import math


class WarmupCosine:
    def __init__(self, optimizer, warmup, max_steps, base_lr):
        self.opt = optimizer
        self.warmup = warmup
        self.max_steps = max_steps
        self.base_lr = base_lr
        self.step_id = 0

    def step(self):
        self.step_id += 1
        if self.step_id < self.warmup:
            lr = self.base_lr * self.step_id / max(1, self.warmup)
        else:
            t = (self.step_id - self.warmup) / max(1, self.max_steps - self.warmup)
            lr = 0.5 * self.base_lr * (1 + math.cos(math.pi * t))
        for group in self.opt.param_groups:
            group["lr"] = lr
