class _Bridge:
    def set_bridge(self, name):
        return None


bridge = _Bridge()


class VideoReader:
    def __init__(self, path):
        self.path = path
        self._len = 1

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        import numpy as np
        return np.zeros((3, 64, 64), dtype=np.uint8)

    def get_batch(self, idxs):
        import torch
        return torch.zeros((len(idxs), 3, 64, 64), dtype=torch.uint8)

    def get_avg_fps(self):
        return 30.0
