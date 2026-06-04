import cv2
import numpy as np
from PIL import Image


def normalize_map(value_map):
    m = value_map.detach().float().cpu().numpy()
    m = m - m.min()
    m = m / (m.max() + 1e-7)
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def overlay_map(image, value_map, image_weight=0.5, use_rgb=True):
    mask = normalize_map(value_map)
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    heatmap = cv2.resize(heatmap, (image.size[0], image.size[1]))
    if use_rgb:
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = np.float32(heatmap) / 255.0

    base = np.asarray(image).astype(np.float32) / 255.0
    cam = (1.0 - image_weight) * heatmap + image_weight * base
    cam = cam / (cam.max() + 1e-7)
    return Image.fromarray(np.uint8(255 * cam))
