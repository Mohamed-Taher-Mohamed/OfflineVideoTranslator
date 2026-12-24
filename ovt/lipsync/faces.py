"""Face finding (OpenCV's bundled Haar cascade: no download), box smoothing, and blending of the new mouth into the frame."""
from typing import List, Optional, Sequence, Tuple

import numpy as np

Box = Tuple[int, int, int, int]            # x1, y1, x2, y2

PAD_BOTTOM = 10                            # Wav2Lip pads the chin by 10 px (pads = 0 10 0 0)
SMOOTH_WINDOW = 5                          # Wav2Lip's get_smoothened_boxes(T=5)
MAX_HOLD = 12                              # frames a lost face is kept from the previous detection


class HaarFaceFinder:
    """Largest frontal face per frame. Detects on a downscaled copy (max 640 px wide) for speed."""

    def __init__(self, min_size: int = 48):
        import cv2
        self.cv2 = cv2
        self.casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.casc.empty():
            raise RuntimeError("OpenCV's face cascade is missing (use opencv-python-headless 4.x).")
        self.min_size = min_size
        self.last: Optional[Box] = None            # the face chosen in the previous call: continuity beats size

    @staticmethod
    def _iou(a: Box, b: Box) -> float:
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        return inter / float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)

    def find(self, frame_bgr: np.ndarray) -> Optional[Box]:
        cv2 = self.cv2
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 640.0 / w)
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else frame_bgr
        g = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        # minNeighbors 8 (not the default 5): at 5 a large false positive (a flag, a logo) can outrank the real face
        f = self.casc.detectMultiScale(g, 1.1, 8, minSize=(max(24, int(self.min_size * scale)),) * 2)
        if len(f) == 0:
            return None
        cands = [(int(x / scale), int(y / scale), int((x + fw) / scale), int((y + fh) / scale)) for x, y, fw, fh in f]
        if self.last is not None:
            best = max(cands, key=lambda b: self._iou(b, self.last))
            if self._iou(best, self.last) > 0.3:
                self.last = best
                return best
        self.last = max(cands, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        return self.last


def fill_and_smooth(boxes: Sequence[Optional[Box]], window: int = SMOOTH_WINDOW, max_hold: int = MAX_HOLD) -> List[Optional[Box]]:
    """Keep the last face for a short gap, then average each box with its neighbours (removes jitter)."""
    filled, last, gap = [], None, 0
    for b in boxes:
        if b is not None:
            last, gap = b, 0
            filled.append(b)
        elif last is not None and gap < max_hold:
            gap += 1
            filled.append(last)
        else:
            filled.append(None)
    out: List[Optional[Box]] = []
    for i, b in enumerate(filled):
        if b is None:
            out.append(None)
            continue
        lo = max(0, i - window // 2)
        nb = [x for x in filled[lo:lo + window] if x is not None]
        out.append(tuple(int(round(v)) for v in np.mean(np.array(nb), axis=0)))
    return out


def padded_box(box: Box, shape) -> Box:
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2 + PAD_BOTTOM)


def blend_mouth(frame: np.ndarray, pred_bgr: np.ndarray, box: Box) -> np.ndarray:
    """Put the predicted face crop back, but only its LOWER part (mouth/chin) with soft edges, so the eyes, hair and
    background stay the original pixels (less visible seams than pasting the whole square)."""
    import cv2
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 8:
        return frame
    pred = cv2.resize(pred_bgr, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    vert = np.clip((ys - 0.42) / 0.16, 0, 1)                       # 0 above ~42% of the face, fully new from ~58% down
    edge = 0.12
    horiz = np.clip(np.minimum(xs, 1 - xs) / edge, 0, 1)
    bottom = np.clip((1 - ys) / 0.06, 0, 1)
    mask = (vert * horiz * bottom)[..., None]
    out = frame.copy()
    region = out[y1:y2, x1:x2].astype(np.float32)
    out[y1:y2, x1:x2] = (pred * mask + region * (1 - mask)).astype(np.uint8)
    return out
