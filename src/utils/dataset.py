from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from src.detect.face_detector import FaceDetector
from src.utils.video_utils import load_video_frames
from src.utils.augmentation import LipAugmentation


class LipReadingDataset(Dataset):
    """Dataset for word-level lip reading (LRW-1000 format).

    Expected directory structure:
        data/LRW-1000/
            <word_label>/
                <video_id>.mp4
                ...
    """

    def __init__(
        self,
        data_root: str,
        label_map: dict[str, list[int]],
        clip_length: int = 75,
        lip_size: tuple = (96, 96),
        fps: int = 25,
        augment: bool = False,
    ):
        self.clip_length = clip_length
        self.lip_size = lip_size
        self.fps = fps
        self.augment = LipAugmentation(p=0.5) if augment else None
        self.samples = self._build_index(data_root, label_map)
        self.detector = FaceDetector()

    def _build_index(self, root: str, label_map: dict) -> list[tuple[str, list[int]]]:
        samples = []
        root_path = Path(root)
        for label_name, pinyin_ids in label_map.items():
            label_dir = root_path / label_name
            if label_dir.is_dir():
                for video_file in label_dir.glob("*.mp4"):
                    samples.append((str(video_file), pinyin_ids))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        video_path, pinyin_ids = self.samples[idx]
        frames = load_video_frames(video_path, target_fps=self.fps, grayscale=False)

        lip_frames = []
        for frame in frames:
            landmarks = self.detector.detect_landmarks(frame)
            if landmarks is not None:
                lip = self.detector.extract_lip_roi(frame, landmarks, self.lip_size)
            else:
                lip = np.zeros(self.lip_size, dtype=np.uint8)
            lip_frames.append(lip)

        clip = np.array(lip_frames)

        if len(clip) < self.clip_length:
            pad = np.repeat(clip[-1:], self.clip_length - len(clip), axis=0)
            clip = np.concatenate([clip, pad])
        elif len(clip) > self.clip_length:
            start = np.random.randint(0, len(clip) - self.clip_length + 1)
            clip = clip[start : start + self.clip_length]

        if self.augment:
            clip = self.augment(clip)

        clip_tensor = torch.from_numpy(clip).float().unsqueeze(0) / 255.0
        label_tensor = torch.tensor(pinyin_ids, dtype=torch.long)
        return clip_tensor, label_tensor

    def __del__(self):
        if hasattr(self, "detector"):
            self.detector.release()
