from typing import Optional
import torch
import torch.nn.functional as F


class ProgressBar:
    def __init__(self, total):
        self.total = int(total) if total is not None else 0
        self.current = 0

    def update_absolute(self, current: int, total: Optional[int] = None):
        self.current = current
        if total is not None:
            self.total = int(total)

    def update(self, step: int = 1):
        self.current += step


def common_upscale(tensor: torch.Tensor, width: int, height: int, mode: str = "lanczos", align: str = "center") -> torch.Tensor:
    if tensor.ndim != 4:
        return tensor
    return F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
