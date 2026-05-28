import random
import numpy as np
import cv2


class LipAugmentation:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, clip: np.ndarray) -> np.ndarray:
        """clip: (T, H, W), grayscale. Return augmented clip same shape."""
        if random.random() > self.p:
            return clip

        aug_type = random.choice(["crop", "flip", "speed", "brightness", "none"])
        if aug_type == "crop":
            clip = self._random_crop(clip)
        elif aug_type == "flip":
            clip = self._horizontal_flip(clip)
        elif aug_type == "speed":
            clip = self._time_stretch(clip)
        elif aug_type == "brightness":
            clip = self._brightness_jitter(clip)
        return clip

    def _random_crop(self, clip: np.ndarray) -> np.ndarray:
        T, H, W = clip.shape
        scale = random.uniform(0.85, 1.0)
        new_h, new_w = int(H * scale), int(W * scale)
        top = random.randint(0, H - new_h)
        left = random.randint(0, W - new_w)
        cropped = clip[:, top : top + new_h, left : left + new_w]
        return np.array([cv2.resize(f, (W, H)) for f in cropped])

    def _horizontal_flip(self, clip: np.ndarray) -> np.ndarray:
        return np.array([cv2.flip(f, 1) for f in clip])

    def _time_stretch(self, clip: np.ndarray) -> np.ndarray:
        T = clip.shape[0]
        scale = random.uniform(0.9, 1.1)
        new_T = max(1, int(T * scale))
        indices = np.linspace(0, T - 1, new_T).astype(np.int32)
        stretched = clip[indices]
        if len(stretched) < T:
            pad = np.repeat(stretched[-1:], T - len(stretched), axis=0)
            stretched = np.concatenate([stretched, pad])
        return stretched[:T]

    def _brightness_jitter(self, clip: np.ndarray) -> np.ndarray:
        factor = random.uniform(0.8, 1.2)
        return np.clip(clip.astype(np.float32) * factor, 0, 255).astype(np.uint8)
