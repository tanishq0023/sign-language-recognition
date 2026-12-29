"""Turns a hand crop into CNN input. Used by dataset building, training data and live inference."""
import cv2
import numpy as np


def to_model_image(crop_bgr, size):
    """BGR crop -> square-padded grayscale uint8 image of shape (size, size)."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    h, w = gray.shape
    side = max(h, w)
    # Pad to square (crops clipped at the frame edge are not square) so the hand is not stretched.
    top, left = (side - h) // 2, (side - w) // 2
    gray = cv2.copyMakeBorder(gray, top, side - h - top, left, side - w - left,
                              cv2.BORDER_REPLICATE)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def to_batch(model_image):
    """(size, size) uint8 -> (1, size, size, 1) float32 in [0, 255]. The model rescales itself."""
    return model_image.astype(np.float32)[np.newaxis, :, :, np.newaxis]
