COLOR_BGR2RGB = 1
CAP_PROP_FPS = 5
CAP_PROP_FRAME_WIDTH = 3
CAP_PROP_FRAME_HEIGHT = 4
CAP_PROP_FRAME_COUNT = 7


class VideoCapture:
    def __init__(self, path):
        self.path = path
        self._opened = True
        self._frame = None

    def isOpened(self):
        return self._opened

    def grab(self):
        return True

    def retrieve(self):
        import numpy as np
        self._frame = np.zeros((64, 64, 3), dtype=np.uint8)
        return True, self._frame

    def get(self, prop):
        if prop == CAP_PROP_FPS:
            return 30.0
        if prop == CAP_PROP_FRAME_WIDTH:
            return 64
        if prop == CAP_PROP_FRAME_HEIGHT:
            return 64
        if prop == CAP_PROP_FRAME_COUNT:
            return 1
        return 0


def cvtColor(frame, code):
    return frame
