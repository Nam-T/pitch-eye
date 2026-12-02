"""Torso (bib / shirt) color features used to split players into teams."""

from __future__ import annotations

import cv2
import numpy as np

from pitch_eye.detection.detections import FloatArray
from pitch_eye.ingest.video import BGRImage

# Torso region inside a person box (fractions of box height / width). Excludes the head
# and legs (shorts, socks and grass would dilute the bib color).
_TORSO_TOP, _TORSO_BOTTOM = 0.15, 0.50
_TORSO_SIDE = 0.25
# A pixel counts as "colored" (bib) when saturated and not too dark.
_MIN_SATURATION = 90
_MIN_VALUE = 70

TORSO_FEATURES = ("torso_sat", "torso_a", "torso_b")


def torso_colors(image: BGRImage, xyxy: FloatArray) -> FloatArray:
    """Per box: (saturated pixel fraction, mean Lab a, mean Lab b) of the torso.

    a/b are centered on 0 (gray). Yellow bibs have a<=0 and high b; red/orange bibs a>0.
    Boxes with no colored pixels get NaN for a/b (e.g. goalkeepers without a bib).
    """
    out = np.full((len(xyxy), 3), np.nan)
    h_img, w_img = image.shape[:2]
    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        h, w = y2 - y1, x2 - x1
        top = int(np.clip(y1 + _TORSO_TOP * h, 0, h_img))
        bottom = int(np.clip(y1 + _TORSO_BOTTOM * h, 0, h_img))
        left = int(np.clip(x1 + _TORSO_SIDE * w, 0, w_img))
        right = int(np.clip(x2 - _TORSO_SIDE * w, 0, w_img))
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        colored = (hsv[..., 1] > _MIN_SATURATION) & (hsv[..., 2] > _MIN_VALUE)
        out[i, 0] = float(colored.mean())
        if colored.any():
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[colored].astype(np.float64)
            out[i, 1:] = lab[:, 1:].mean(axis=0) - 128.0
    return out
