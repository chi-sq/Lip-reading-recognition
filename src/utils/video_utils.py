from pathlib import Path
import cv2
import numpy as np


def load_video_frames(
    video_path: str | Path, target_fps: int = 25, grayscale: bool = False
) -> np.ndarray:
    """Load video and return frames as (T, H, W, C) numpy array."""
    cap = cv2.VideoCapture(str(video_path))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        source_fps = 25
    stride = max(1, int(source_fps / target_fps))

    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            if grayscale:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(frame)
        idx += 1
    cap.release()
    return np.array(frames) if grayscale else np.stack(frames)


def extract_clips(
    frames: np.ndarray, clip_length: int = 75, stride: int = 25
) -> list[np.ndarray]:
    """Sliding window: convert long video into fixed-length clips."""
    if len(frames) < clip_length:
        return []
    clips = []
    for start in range(0, len(frames) - clip_length + 1, stride):
        clips.append(frames[start : start + clip_length])
    return clips
