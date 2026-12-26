"""Physical RGB capture owned by one Windows player thread."""
import ctypes
from ctypes import wintypes

import numpy as np
from PIL import ImageGrab

from .board import Stuck


class RegionCapture:
    def __init__(self):
        self.screen = None
        self.use_mss = True

    def grab(self, box):
        if self.use_mss:
            try:
                from mss import MSS
                from mss.exception import ScreenShotError
            except ImportError:
                self.use_mss = False
            else:
                import cv2
                try:
                    if self.screen is None:
                        self.screen = MSS()
                    return cv2.cvtColor(np.asarray(self.screen.grab(box)), cv2.COLOR_BGRA2RGB)
                except (OSError, ScreenShotError):
                    self.close()
                    self.use_mss = False
        return np.asarray(ImageGrab.grab(bbox=box, all_screens=True, include_layered_windows=True).convert("RGB"))

    def close(self):
        if self.screen is not None:
            self.screen.close()
            self.screen = None


def _cloaked(hwnd):
    # A window on another Windows virtual desktop may still have WS_VISIBLE.
    try:
        attribute = ctypes.windll.dwmapi.DwmGetWindowAttribute
    except (AttributeError, OSError):
        return False
    value = wintypes.DWORD()
    return attribute(wintypes.HWND(hwnd), 14, ctypes.byref(value), ctypes.sizeof(value)) == 0 and bool(value.value)


def check_clear_region(user, hwnd, box):
    """Reject intersecting visible top-level windows above the bound window."""
    left, top, right, bottom = box
    seen = {hwnd}
    other = user.GetWindow(hwnd, 3)  # GW_HWNDPREV, towards the top of the Z order
    rect = wintypes.RECT()
    while other:
        if other in seen:
            raise Stuck("窗口层叠顺序正在变化。")
        seen.add(other)
        if user.IsWindowVisible(other) and not user.IsIconic(other):
            if not user.GetWindowRect(other, ctypes.byref(rect)):
                raise Stuck("无法核验棋盘上方窗口的位置。")
            if (left < rect.right and rect.left < right and top < rect.bottom and rect.top < bottom
                    and not _cloaked(other)):
                raise Stuck("棋盘被其他窗口遮挡。")
        other = user.GetWindow(other, 3)
