import torch


class LPIPS:
    def __init__(self, net="alex"):
        self.net = net

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, a, b):
        return torch.zeros(1, 1, 1, 1)
