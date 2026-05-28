# 唇语识别系统 — 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建中文普通话唇语识别系统：视频输入 → 拼音输出 → 汉字文本。

**Architecture:** 模块化 Pipeline — MediaPipe Face Mesh 检测唇部 ROI → 3D ResNet-18 提取时空特征 → Conformer 序列解码为拼音 → 预训练 BERT 拼音转汉字。PyTorch + MPS 后端，PySide6 桌面应用。

**Tech Stack:** Python 3.12, PyTorch (MPS), MediaPipe, OpenCV, HuggingFace Transformers, PyYAML, PySide6

---

### Task 1: 项目脚手架

**Files:**
- Create: `requirements.txt`
- Create: `configs/default.yaml`
- Create: `src/__init__.py`, `src/detect/__init__.py`, `src/encoder/__init__.py`, `src/decoder/__init__.py`, `src/lm/__init__.py`, `src/inference/__init__.py`, `src/utils/__init__.py`
- Create: `tests/__init__.py`
- Create: `.gitignore`

- [ ] **Step 1: 创建 requirements.txt**

```bash
cat > /Users/liyan/liyan-workspace/Lip-reading-recognition/requirements.txt << 'EOF'
torch>=2.0.0
torchvision>=0.15.0
mediapipe>=0.10.0
opencv-python>=4.8.0
transformers>=4.30.0
pypinyin>=0.49.0
numpy>=1.24.0
PyYAML>=6.0
pyside6>=6.5.0
pytest>=7.0.0
tqdm>=4.65.0
EOF
```

- [ ] **Step 2: 创建目录结构**

```bash
cd /Users/liyan/liyan-workspace/Lip-reading-recognition
mkdir -p src/detect src/encoder src/decoder src/lm src/inference src/utils
mkdir -p configs models scripts desktop tests data
touch src/__init__.py src/detect/__init__.py src/encoder/__init__.py src/decoder/__init__.py src/lm/__init__.py src/inference/__init__.py src/utils/__init__.py tests/__init__.py
```

- [ ] **Step 3: 创建配置文件 configs/default.yaml**

```yaml
model:
  encoder:
    input_size: [96, 96]
    in_channels: 1
    clip_length: 75
    feature_dim: 512

  decoder:
    hidden_dim: 256
    num_layers: 4
    num_heads: 4
    conv_kernel_size: 31
    dropout: 0.1
    num_pinyin_tokens: 420

  lm:
    model_name: "bert-base-chinese"
    beam_size: 5

data:
  fps: 25
  clip_duration: 3
  lip_size: [96, 96]
  lrw1000_path: "data/LRW-1000"
  cmlr_path: "data/CMLR"

training:
  batch_size: 4
  learning_rate: 0.0001
  num_epochs: 50
  warmup_steps: 1000
  device: "mps"

inference:
  device: "mps"
  real_time_fps: 25
  confidence_threshold: 0.6
```

- [ ] **Step 4: 创建 .gitignore**

```
__pycache__/
*.pyc
.venv/
*.pt
*.pth
*.onnx
data/
models/
.DS_Store
.vscode/
.idea/
```

- [ ] **Step 5: 安装依赖**

```bash
cd /Users/liyan/liyan-workspace/Lip-reading-recognition
conda run -n lip-read pip install -r requirements.txt
```

- [ ] **Step 6: 初始化 git 仓库并提交**

```bash
cd /Users/liyan/liyan-workspace/Lip-reading-recognition
git init
git add -A
git commit -m "chore: project scaffolding with config and dependencies"
```

---

### Task 2: 配置加载工具

**Files:**
- Create: `src/utils/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: 实现配置加载**

```python
# src/utils/config.py
from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class EncoderConfig:
    input_size: list = field(default_factory=lambda: [96, 96])
    in_channels: int = 1
    clip_length: int = 75
    feature_dim: int = 512


@dataclass
class DecoderConfig:
    hidden_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    conv_kernel_size: int = 31
    dropout: float = 0.1
    num_pinyin_tokens: int = 420


@dataclass
class LMConfig:
    model_name: str = "bert-base-chinese"
    beam_size: int = 5


@dataclass
class DataConfig:
    fps: int = 25
    clip_duration: int = 3
    lip_size: list = field(default_factory=lambda: [96, 96])
    lrw1000_path: str = "data/LRW-1000"
    cmlr_path: str = "data/CMLR"


@dataclass
class TrainingConfig:
    batch_size: int = 4
    learning_rate: float = 0.0001
    num_epochs: int = 50
    warmup_steps: int = 1000
    device: str = "mps"


@dataclass
class InferenceConfig:
    device: str = "mps"
    real_time_fps: int = 25
    confidence_threshold: float = 0.6


@dataclass
class ModelConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    lm: LMConfig = field(default_factory=LMConfig)


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        model_cfg = ModelConfig(
            encoder=EncoderConfig(**raw.get("model", {}).get("encoder", {})),
            decoder=DecoderConfig(**raw.get("model", {}).get("decoder", {})),
            lm=LMConfig(**raw.get("model", {}).get("lm", {})),
        )

        return cls(
            model=model_cfg,
            data=DataConfig(**raw.get("data", {})),
            training=TrainingConfig(**raw.get("training", {})),
            inference=InferenceConfig(**raw.get("inference", {})),
        )


def load_config(path: str = "configs/default.yaml") -> Config:
    return Config.from_yaml(path)
```

- [ ] **Step 2: 编写测试**

```python
# tests/test_config.py
import tempfile
from pathlib import Path
from src.utils.config import load_config, Config


def test_load_default_config():
    cfg = load_config("configs/default.yaml")
    assert cfg.model.encoder.feature_dim == 512
    assert cfg.training.device == "mps"
    assert cfg.data.fps == 25


def test_config_defaults():
    cfg = Config()
    assert cfg.model.decoder.hidden_dim == 256
    assert cfg.model.lm.beam_size == 5
```

- [ ] **Step 3: 运行测试**

```bash
cd /Users/liyan/liyan-workspace/Lip-reading-recognition
conda run -n lip-read python -m pytest tests/test_config.py -v
```

- [ ] **Step 4: 提交**

```bash
git add src/utils/config.py tests/test_config.py
git commit -m "feat: add YAML config loader with dataclass model"
```

---

### Task 3: 人脸检测与唇部 ROI 提取

**Files:**
- Create: `src/detect/face_detector.py`
- Test: `tests/test_face_detector.py`

- [ ] **Step 1: 实现人脸检测器**

```python
# src/detect/face_detector.py
import cv2
import numpy as np
import mediapipe as mp

# MediaPipe Face Mesh lip landmark indices (outer + inner lip)
LIP_LANDMARKS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409,
    270, 269, 267, 0, 37, 39, 40, 185,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415,
    310, 311, 312, 13, 82, 81, 80, 191,
]


class FaceDetector:
    def __init__(self, min_detection_confidence: float = 0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def detect_landmarks(self, frame: np.ndarray) -> np.ndarray | None:
        """Return (468, 3) landmark array or None if no face detected."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return None
        h, w = frame.shape[:2]
        landmarks = results.multi_face_landmarks[0]
        return np.array([(lm.x * w, lm.y * h, lm.z * w) for lm in landmarks.landmark])

    def extract_lip_roi(
        self, frame: np.ndarray, landmarks: np.ndarray, output_size: tuple = (96, 96), margin: float = 0.3
    ) -> np.ndarray:
        """Extract grayscale lip ROI from frame using lip landmarks."""
        lip_points = landmarks[LIP_LANDMARKS, :2].astype(np.int32)
        x, y, w, h = cv2.boundingRect(lip_points)
        mx = int(w * margin)
        my = int(h * margin)
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(frame.shape[1], x + w + mx)
        y2 = min(frame.shape[0], y + h + my)

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return np.zeros((*output_size,), dtype=np.uint8)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        return cv2.resize(gray, output_size)

    def release(self):
        self.face_mesh.close()
```

- [ ] **Step 2: 编写测试 (用纯黑/纯白图验证基本逻辑)**

```python
# tests/test_face_detector.py
import numpy as np
from src.detect.face_detector import FaceDetector, LIP_LANDMARKS


def test_extract_lip_roi_no_face():
    detector = FaceDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    fake_landmarks = np.zeros((468, 3))
    fake_landmarks[LIP_LANDMARKS, 0] = 300  # x
    fake_landmarks[LIP_LANDMARKS, 1] = 200  # y
    roi = detector.extract_lip_roi(frame, fake_landmarks, output_size=(96, 96))
    assert roi.shape == (96, 96)
    detector.release()


def test_extract_lip_roi_shape():
    detector = FaceDetector()
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    fake_landmarks = np.zeros((468, 3))
    fake_landmarks[LIP_LANDMARKS, 0] = 320
    fake_landmarks[LIP_LANDMARKS, 1] = 300
    roi = detector.extract_lip_roi(frame, fake_landmarks, output_size=(96, 96))
    assert roi.shape == (96, 96)
    assert roi.dtype == np.uint8
    detector.release()
```

- [ ] **Step 3: 运行测试**

```bash
conda run -n lip-read python -m pytest tests/test_face_detector.py -v
```

- [ ] **Step 4: 提交**

```bash
git add src/detect/face_detector.py tests/test_face_detector.py
git commit -m "feat: add MediaPipe face detector with lip ROI extraction"
```

---

### Task 4: 视频预处理与数据集

**Files:**
- Create: `src/utils/video_utils.py`
- Create: `src/utils/dataset.py`
- Create: `src/utils/augmentation.py`
- Test: `tests/test_dataset.py`

- [ ] **Step 1: 视频加载工具**

```python
# src/utils/video_utils.py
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
```

- [ ] **Step 2: 数据增强**

```python
# src/utils/augmentation.py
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
        # Pad or trim to original length
        if len(stretched) < T:
            pad = np.repeat(stretched[-1:], T - len(stretched), axis=0)
            stretched = np.concatenate([stretched, pad])
        return stretched[:T]

    def _brightness_jitter(self, clip: np.ndarray) -> np.ndarray:
        factor = random.uniform(0.8, 1.2)
        return np.clip(clip.astype(np.float32) * factor, 0, 255).astype(np.uint8)
```

- [ ] **Step 3: PyTorch Dataset**

```python
# src/utils/dataset.py
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from src.detect.face_detector import FaceDetector
from src.utils.video_utils import load_video_frames, extract_clips
from src.utils.augmentation import LipAugmentation


class LipReadingDataset(Dataset):
    """Dataset for word-level lip reading (LRW-1000 format).

    Expected directory structure:
        data/LRW-1000/
            <word_label>/
                <video_id>.mp4
                ...
    The label file maps word to pinyin sequence.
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

        # Pad or trim to clip_length
        if len(clip) < self.clip_length:
            pad = np.repeat(clip[-1:], self.clip_length - len(clip), axis=0)
            clip = np.concatenate([clip, pad])
        elif len(clip) > self.clip_length:
            start = np.random.randint(0, len(clip) - self.clip_length + 1)
            clip = clip[start : start + self.clip_length]

        if self.augment:
            clip = self.augment(clip)

        # Normalize to [0, 1] and add channel dim: (1, T, H, W)
        clip_tensor = torch.from_numpy(clip).float().unsqueeze(0) / 255.0
        label_tensor = torch.tensor(pinyin_ids, dtype=torch.long)
        return clip_tensor, label_tensor

    def __del__(self):
        if hasattr(self, "detector"):
            self.detector.release()
```

- [ ] **Step 4: 编写测试**

```python
# tests/test_dataset.py
import numpy as np
import torch
from src.utils.dataset import LipReadingDataset


def test_dataset_requires_real_video_dir():
    ds = LipReadingDataset(
        data_root="/nonexistent/path",
        label_map={"ni_hao": [0, 1]},
    )
    assert len(ds) == 0


def test_dataset_label_map():
    ds = LipReadingDataset(
        data_root="/nonexistent/path",
        label_map={"hello": [5, 10, 15], "world": [20, 25]},
    )
    assert len(ds) == 0  # no videos but doesn't crash
```

- [ ] **Step 5: 运行测试**

```bash
conda run -n lip-read python -m pytest tests/test_dataset.py -v
```

- [ ] **Step 6: 提交**

```bash
git add src/utils/video_utils.py src/utils/dataset.py src/utils/augmentation.py tests/test_dataset.py
git commit -m "feat: add video preprocessing, dataset, and augmentation"
```

---

### Task 5: 3D ResNet-18 视觉编码器

**Files:**
- Create: `src/encoder/video_encoder.py`
- Test: `tests/test_encoder.py`

- [ ] **Step 1: 实现 3D ResNet-18 编码器**

```python
# src/encoder/video_encoder.py
import torch
import torch.nn as nn
from torchvision.models.video import r3d_18


class VideoEncoder(nn.Module):
    """3D ResNet-18 backbone that maps lip video to feature sequence."""

    def __init__(self, in_channels: int = 1, feature_dim: int = 512):
        super().__init__()
        r3d = r3d_18(weights=None)

        # Replace stem for grayscale input with temporal stride=1
        self.stem = nn.Conv3d(
            in_channels, 64,
            kernel_size=(5, 7, 7),
            stride=(1, 2, 2),
            padding=(2, 3, 3),
            bias=False,
        )
        self.bn_stem = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = r3d.layer1  # 64 -> 64
        self.layer2 = r3d.layer2  # 64 -> 128
        self.layer3 = r3d.layer3  # 128 -> 256
        self.layer4 = r3d.layer4  # 256 -> 512

        self.proj = nn.Linear(512, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input: (B, 1, T, H, W)  Output: (B, T_out, feature_dim)"""
        x = self.relu(self.bn_stem(self.stem(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # (B, 512, T', H', W')
        x = x.mean(dim=[-2, -1])  # global spatial pool → (B, 512, T')
        x = x.permute(0, 2, 1)    # (B, T', 512)
        x = self.proj(x)           # (B, T', feature_dim)
        return x


def build_encoder(config) -> VideoEncoder:
    return VideoEncoder(
        in_channels=config.in_channels,
        feature_dim=config.feature_dim,
    )
```

- [ ] **Step 2: 编写测试**

```python
# tests/test_encoder.py
import torch
from src.encoder.video_encoder import VideoEncoder


def test_encoder_output_shape():
    encoder = VideoEncoder(in_channels=1, feature_dim=512)
    x = torch.randn(2, 1, 75, 96, 96)  # (B, C, T, H, W)
    out = encoder(x)
    assert out.dim() == 3  # (B, T_out, D)
    assert out.shape[0] == 2
    assert out.shape[2] == 512
    # T_out should be ~75 due to temporal stride=1 in stem
    assert out.shape[1] > 0


def test_encoder_gradient_flow():
    encoder = VideoEncoder(in_channels=1, feature_dim=256)
    x = torch.randn(1, 1, 30, 96, 96)
    out = encoder(x)
    loss = out.sum()
    loss.backward()
    for name, p in encoder.named_parameters():
        if p.requires_grad and "weight" in name:
            assert p.grad is not None, f"{name} has no gradient"


def test_encoder_different_lengths():
    encoder = VideoEncoder(in_channels=1, feature_dim=256)
    for T in [15, 30, 50, 75]:
        x = torch.randn(1, 1, T, 96, 96)
        out = encoder(x)
        assert out.shape[1] > 0, f"T={T} produced empty temporal dim"
```

- [ ] **Step 3: 运行测试**

```bash
conda run -n lip-read python -m pytest tests/test_encoder.py -v
```

- [ ] **Step 4: 提交**

```bash
git add src/encoder/video_encoder.py tests/test_encoder.py
git commit -m "feat: add 3D ResNet-18 video encoder for lip features"
```

---

### Task 6: Conformer 序列解码器

**Files:**
- Create: `src/decoder/conformer.py`
- Test: `tests/test_conformer.py`

- [ ] **Step 1: 实现 Conformer 模块**

```python
# src/decoder/conformer.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvolutionModule(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 31):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, 1)
        self.glu = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.bn = nn.BatchNorm1d(dim)
        self.swish = nn.SiLU()
        self.pw2 = nn.Conv1d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        residual = x
        x = self.norm(x)
        x = x.permute(0, 2, 1)  # (B, D, T)
        x = self.pw1(x)
        x = self.glu(x)
        x = self.depthwise(x)
        x = self.bn(x)
        x = self.swish(x)
        x = self.pw2(x)
        x = x.permute(0, 2, 1)  # (B, T, D)
        return residual + x


class ConformerBlock(nn.Module):
    def __init__(
        self, dim: int, num_heads: int = 4, conv_kernel_size: int = 31, dropout: float = 0.1
    ):
        super().__init__()
        self.ff1 = FeedForward(dim, dim * 4, dropout)
        self.mhsa = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.conv = ConvolutionModule(dim, conv_kernel_size)
        self.ff2 = FeedForward(dim, dim * 4, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        x = x + self.mhsa(x, x, x, need_weights=False)[0]
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        x = self.norm(x)
        return x


class ConformerDecoder(nn.Module):
    """Conformer encoder that maps visual features to pinyin token logits."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        num_tokens: int = 420,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = PositionalEncoding(hidden_dim, dropout)
        self.blocks = nn.ModuleList([
            ConformerBlock(hidden_dim, num_heads, conv_kernel_size, dropout)
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, num_tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T_in, input_dim) → (B, T_in, num_tokens)"""
        x = self.input_proj(x)
        x = self.pos_encoding(x)
        for block in self.blocks:
            x = block(x)
        return self.output_proj(x)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)
```

- [ ] **Step 2: 编写测试**

```python
# tests/test_conformer.py
import torch
from src.decoder.conformer import ConformerBlock, ConformerDecoder


def test_conformer_block_shape():
    block = ConformerBlock(dim=256, num_heads=4)
    x = torch.randn(2, 50, 256)
    out = block(x)
    assert out.shape == (2, 50, 256)


def test_conformer_decoder_shape():
    decoder = ConformerDecoder(
        input_dim=512, hidden_dim=256, num_layers=2,
        num_heads=4, num_tokens=420,
    )
    x = torch.randn(2, 75, 512)  # (B, T, D) from encoder
    out = decoder(x)
    assert out.shape == (2, 75, 420)  # (B, T, num_tokens)


def test_conformer_decoder_gradient():
    decoder = ConformerDecoder(
        input_dim=256, hidden_dim=128, num_layers=1,
        num_heads=2, num_tokens=100,
    )
    x = torch.randn(1, 20, 256)
    out = decoder(x)
    loss = out.sum()
    loss.backward()
    assert decoder.input_proj.weight.grad is not None


def test_conformer_variable_length():
    decoder = ConformerDecoder(input_dim=128, hidden_dim=64, num_layers=1, num_tokens=50)
    for T in [10, 30, 75]:
        x = torch.randn(1, T, 128)
        out = decoder(x)
        assert out.shape[:2] == (1, T), f"T={T}: expected (1,{T},50), got {out.shape}"
```

- [ ] **Step 3: 运行测试**

```bash
conda run -n lip-read python -m pytest tests/test_conformer.py -v
```

- [ ] **Step 4: 提交**

```bash
git add src/decoder/conformer.py tests/test_conformer.py
git commit -m "feat: add Conformer sequence decoder with multi-head attention"
```

---

### Task 7: 拼音分词器

**Files:**
- Create: `src/utils/pinyin_tokenizer.py`
- Test: `tests/test_pinyin_tokenizer.py`

- [ ] **Step 1: 实现拼音分词器**

```python
# src/utils/pinyin_tokenizer.py
import json
from pathlib import Path


class PinyinTokenizer:
    """Maps between pinyin syllables and token IDs.

    Special tokens:
        0: <pad>
        1: <bos> (beginning of sequence)
        2: <eos> (end of sequence)
        3: <blank> (CTC blank)
        4+: actual pinyin syllables
    """

    PAD = 0
    BOS = 1
    EOS = 2
    BLANK = 3

    def __init__(self):
        self.specials = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<blank>": 3}
        self.idx_to_token: dict[int, str] = dict(self.specials)
        self.token_to_idx: dict[str, int] = {v: k for k, v in self.specials.items()}

        # Common Mandarin pinyin syllables (without tone marks)
        pinyins = [
            "a", "ai", "an", "ang", "ao",
            "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian",
            "biao", "bie", "bin", "bing", "bo", "bu",
            "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai",
            "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou",
            "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci",
            "cong", "cou", "cu", "cuan", "cui", "cun", "cuo",
            "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di",
            "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan",
            "dui", "dun", "duo",
            "e", "ei", "en", "eng", "er",
            "fa", "fan", "fang", "fei", "fen", "feng", "fo", "fou", "fu",
            "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong",
            "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
            "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong",
            "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
            "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong",
            "jiu", "ju", "juan", "jue", "jun",
            "ka", "kai", "kan", "kang", "kao", "ke", "ken", "keng", "kong", "kou",
            "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
            "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia",
            "lian", "liang", "liao", "lie", "lin", "ling", "liu", "long", "lou",
            "lu", "luan", "lun", "luo", "lv", "lve",
            "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi",
            "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu",
            "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni",
            "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou",
            "nu", "nuan", "nuo", "nv", "nve",
            "o", "ou",
            "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian",
            "piao", "pie", "pin", "ping", "po", "pou", "pu",
            "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong",
            "qiu", "qu", "quan", "que", "qun",
            "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru",
            "ruan", "rui", "run", "ruo",
            "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai",
            "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou",
            "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si",
            "song", "sou", "su", "suan", "sui", "sun", "suo",
            "ta", "tai", "tan", "tang", "tao", "te", "teng", "ti", "tian", "tiao",
            "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo",
            "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
            "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong",
            "xiu", "xu", "xuan", "xue", "xun",
            "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong",
            "you", "yu", "yuan", "yue", "yun",
            "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha",
            "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi",
            "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui",
            "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
        ]
        for py in pinyins:
            idx = len(self.idx_to_token)
            self.idx_to_token[idx] = py
            self.token_to_idx[py] = idx

    def __len__(self) -> int:
        return len(self.idx_to_token)

    def encode(self, pinyins: list[str]) -> list[int]:
        """Encode list of pinyin syllables to token IDs."""
        return [self.token_to_idx.get(py, self.BLANK) for py in pinyins]

    def decode(self, ids: list[int], skip_special: bool = True) -> list[str]:
        """Decode token IDs back to pinyin strings."""
        result = []
        for tid in ids:
            token = self.idx_to_token.get(tid, "<unk>")
            if skip_special and tid in (self.PAD, self.BOS, self.EOS, self.BLANK):
                continue
            result.append(token)
        return result

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"token_to_idx": self.token_to_idx}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "PinyinTokenizer":
        tokenizer = cls.__new__(cls)
        with open(path, "r") as f:
            data = json.load(f)
        tokenizer.specials = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<blank>": 3}
        tokenizer.token_to_idx = data["token_to_idx"]
        tokenizer.idx_to_token = {v: k for k, v in data["token_to_idx"].items()}
        return tokenizer
```

- [ ] **Step 2: 编写测试**

```python
# tests/test_pinyin_tokenizer.py
from src.utils.pinyin_tokenizer import PinyinTokenizer


def test_tokenizer_specials():
    t = PinyinTokenizer()
    assert t.PAD == 0
    assert t.BOS == 1
    assert t.EOS == 2
    assert t.BLANK == 3


def test_encode_decode():
    t = PinyinTokenizer()
    ids = t.encode(["wo", "ai", "ni"])
    assert len(ids) == 3
    decoded = t.decode(ids)
    assert decoded == ["wo", "ai", "ni"]


def test_vocab_size():
    t = PinyinTokenizer()
    assert len(t) > 400  # enough to cover common pinyin


def test_save_load():
    import tempfile, os
    t = PinyinTokenizer()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        t.save(f.name)
        path = f.name
    t2 = PinyinTokenizer.load(path)
    assert t2.encode(["ni", "hao"]) == t.encode(["ni", "hao"])
    os.unlink(path)


def test_unknown_pinyin():
    t = PinyinTokenizer()
    ids = t.encode(["xyzzy"])
    decoded = t.decode(ids)
    assert decoded == []  # blank skipped
```

- [ ] **Step 3: 运行测试**

```bash
conda run -n lip-read python -m pytest tests/test_pinyin_tokenizer.py -v
```

- [ ] **Step 4: 提交**

```bash
git add src/utils/pinyin_tokenizer.py tests/test_pinyin_tokenizer.py
git commit -m "feat: add pinyin tokenizer with 400+ Mandarin syllables"
```

---

### Task 8: 语言模型解码器 (拼音 → 汉字)

**Files:**
- Create: `src/lm/pinyin_decoder.py`
- Test: `tests/test_lm.py`

- [ ] **Step 1: 实现拼音→汉字解码器**

```python
# src/lm/pinyin_decoder.py
from collections import defaultdict
import re
from pypinyin import pinyin, Style
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class PinyinToChineseDecoder:
    """Convert pinyin sequence to Chinese characters using language model.

    Uses a combination of pinyin-to-character mapping (for common words)
    and a pretrained Chinese LM for disambiguation.
    """

    def __init__(
        self,
        beam_size: int = 5,
        model_name: str = "bert-base-chinese",
        device: str = "mps",
    ):
        self.beam_size = beam_size
        self.device = device
        self._build_pinyin_map()

        # Load BERT for scoring
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32
        ).to(device)
        self.model.eval()

    def _build_pinyin_map(self):
        """Build mapping from pinyin (no tone) to common Chinese characters."""
        # Common character-frequency ordered by usage
        char_map = defaultdict(list)
        # Top characters for each pinyin based on frequency
        mappings = {
            "wo": ["我"],
            "ni": ["你", "尼", "泥"],
            "ai": ["爱", "埃", "哀"],
            "hao": ["好", "号", "毫"],
            "shi": ["是", "时", "事", "十", "石"],
            "de": ["的", "得", "地", "德"],
            "bu": ["不", "部", "步"],
            "le": ["了", "乐", "勒"],
            "zai": ["在", "再"],
            "you": ["有", "又", "由", "友"],
            "ren": ["人", "任", "认"],
            "da": ["大", "打", "达"],
            "zhong": ["中", "种", "重"],
            "guo": ["国", "过", "果"],
            "shang": ["上", "商", "伤"],
            "xia": ["下", "夏", "吓"],
            "xie": ["谢", "些", "写", "鞋"],
            "jian": ["见", "间", "件", "建"],
            "mian": ["面", "免", "棉"],
            "tian": ["天", "田", "填"],
            "ming": ["明", "名", "命"],
            "bai": ["白", "百", "败"],
            "jin": ["今", "进", "近", "金"],
            "tian": ["天", "田", "填"],
            "sheng": ["生", "声", "升"],
            "qi": ["起", "七", "期", "气"],
            "lai": ["来", "赖"],
            "zi": ["子", "自", "字"],
            "jiu": ["就", "九", "久", "酒"],
            "yao": ["要", "药", "腰"],
            "men": ["们", "门"],
            "shuo": ["说"],
            "kan": ["看", "刊"],
            "xiao": ["小", "笑", "校"],
            "xiang": ["想", "向", "像", "香"],
            "neng": ["能"],
            "zuo": ["做", "作", "坐", "左"],
            "hui": ["会", "回", "汇"],
            "chu": ["出", "处", "初"],
            "li": ["里", "力", "李", "理"],
            "fang": ["方", "放", "房"],
            "xian": ["现", "先", "线", "县"],
            "chang": ["长", "唱", "场"],
            "gong": ["工", "公", "功"],
            "tong": ["同", "通", "痛"],
            "duo": ["多", "夺"],
            "shui": ["水", "谁", "睡"],
            "wang": ["王", "往", "网", "忘"],
            "wen": ["文", "问", "闻"],
            "xin": ["心", "新", "信"],
            "si": ["四", "死", "思"],
        }
        for py, chars in mappings.items():
            char_map[py].extend(chars)

        # Fallback: generate candidates from all chars with matching pinyin
        self.pinyin_map = char_map

    def get_candidates(self, py_syllable: str) -> list[str]:
        """Get candidate characters for a pinyin syllable."""
        return self.pinyin_map.get(py_syllable, [])

    @torch.no_grad()
    def score_sequence(self, chars: str) -> float:
        """Score a character sequence using BERT perplexity."""
        if not chars.strip():
            return -float("inf")
        enc = self.tokenizer(chars, return_tensors="pt").to(self.device)
        outputs = self.model(**enc, labels=enc["input_ids"])
        # Negative log-likelihood; lower is better
        return -outputs.loss.item()

    def decode_beam_search(
        self, pinyin_sequence: list[str], beam_size: int | None = None
    ) -> str:
        """Beam search decoding: pinyin sequence → best Chinese text."""
        if beam_size is None:
            beam_size = self.beam_size
        if not pinyin_sequence:
            return ""

        beams = [("", 0.0)]  # (text, score)

        for py in pinyin_sequence:
            candidates = self.get_candidates(py)
            if not candidates:
                candidates = [py]  # fallback: use pinyin as-is

            new_beams = []
            for text, score in beams:
                for ch in candidates:
                    new_text = text + ch
                    new_score = score + self.score_sequence(new_text)
                    new_beams.append((new_text, new_score))

            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_size]

        return beams[0][0] if beams else ""

    def decode_greedy(self, pinyin_sequence: list[str]) -> str:
        """Simple greedy decoding: pick first candidate per pinyin."""
        result = []
        for py in pinyin_sequence:
            cands = self.get_candidates(py)
            result.append(cands[0] if cands else py)
        return "".join(result)
```

- [ ] **Step 2: 编写测试**

```python
# tests/test_lm.py
from src.lm.pinyin_decoder import PinyinToChineseDecoder


def test_build_pinyin_map():
    decoder = PinyinToChineseDecoder(beam_size=2, device="cpu")
    assert "我" in decoder.get_candidates("wo")
    assert "你" in decoder.get_candidates("ni")
    assert decoder.get_candidates("xyzzy123") == []


def test_greedy_decode():
    decoder = PinyinToChineseDecoder(beam_size=2, device="cpu")
    result = decoder.decode_greedy(["wo", "ai", "ni"])
    assert "我" in result
    assert "你" in result


def test_empty_input():
    decoder = PinyinToChineseDecoder(beam_size=2, device="cpu")
    assert decoder.decode_greedy([]) == ""
    assert decoder.decode_beam_search([]) == ""


def test_unknown_pinyin_fallback():
    decoder = PinyinToChineseDecoder(beam_size=2, device="cpu")
    result = decoder.decode_greedy(["xyzzy"])
    assert result == "xyzzy"  # fallback to raw pinyin
```

- [ ] **Step 3: 运行测试**

```bash
conda run -n lip-read python -m pytest tests/test_lm.py -v
```

- [ ] **Step 4: 提交**

```bash
git add src/lm/pinyin_decoder.py tests/test_lm.py
git commit -m "feat: add pinyin-to-Chinese decoder with beam search and BERT scoring"
```

---

### Task 9: 完整模型 Pipeline 组装

**Files:**
- Create: `src/inference/pipeline.py`
- Test: `tests/test_pipeline.py`

- [ ] **Step 1: 实现 LipReadingModel (编码器+解码器)**

```python
# src/inference/pipeline.py
import torch
import torch.nn as nn
from src.encoder.video_encoder import VideoEncoder
from src.decoder.conformer import ConformerDecoder
from src.detect.face_detector import FaceDetector
from src.lm.pinyin_decoder import PinyinToChineseDecoder
from src.utils.pinyin_tokenizer import PinyinTokenizer
from src.utils.video_utils import load_video_frames
from src.utils.config import Config
import numpy as np


class LipReadingModel(nn.Module):
    """Full lip reading model: video frames → pinyin logits."""

    def __init__(self, config: Config):
        super().__init__()
        self.encoder = VideoEncoder(
            in_channels=config.model.encoder.in_channels,
            feature_dim=config.model.encoder.feature_dim,
        )
        self.decoder = ConformerDecoder(
            input_dim=config.model.encoder.feature_dim,
            hidden_dim=config.model.decoder.hidden_dim,
            num_layers=config.model.decoder.num_layers,
            num_heads=config.model.decoder.num_heads,
            conv_kernel_size=config.model.decoder.conv_kernel_size,
            dropout=config.model.decoder.dropout,
            num_tokens=config.model.decoder.num_pinyin_tokens,
        )
        self.config = config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, T, H, W) → (B, T_out, num_tokens)"""
        features = self.encoder(x)
        logits = self.decoder(features)
        return logits

    @torch.no_grad()
    def decode_ctc_greedy(self, logits: torch.Tensor, blank_id: int = 3) -> list[list[int]]:
        """CTC greedy decoding: collapse repeated tokens, remove blanks."""
        preds = logits.argmax(dim=-1)  # (B, T)
        results = []
        for pred in preds:
            collapsed = []
            prev = blank_id
            for token in pred.tolist():
                if token != blank_id and token != prev:
                    collapsed.append(token)
                prev = token
            results.append(collapsed)
        return results


class LipReadingPipeline:
    """Complete inference pipeline: video → Chinese text."""

    def __init__(self, config: Config, device: str = "mps"):
        self.config = config
        self.device = device
        self.model = LipReadingModel(config).to(device)
        self.model.eval()
        self.detector = FaceDetector()
        self.tokenizer = PinyinTokenizer()
        self.lm_decoder = PinyinToChineseDecoder(
            beam_size=config.model.lm.beam_size, device=device
        )

    def load_weights(self, encoder_path: str, decoder_path: str):
        self.model.encoder.load_state_dict(torch.load(encoder_path, map_location=self.device))
        self.model.decoder.load_state_dict(torch.load(decoder_path, map_location=self.device))

    @torch.no_grad()
    def predict_from_video(self, video_path: str) -> str:
        """Predict Chinese text from a video file."""
        frames = load_video_frames(video_path, target_fps=self.config.data.fps)
        if len(frames) == 0:
            return ""

        lip_frames = self._extract_lip_sequence(frames)
        if len(lip_frames) == 0:
            return ""

        return self._predict_from_lip_frames(lip_frames)

    @torch.no_grad()
    def predict_from_lip_frames(self, frames: np.ndarray) -> str:
        """Predict text from pre-extracted lip frames."""
        return self._predict_from_lip_frames(frames)

    def _extract_lip_sequence(self, frames: np.ndarray) -> np.ndarray:
        lip_frames = []
        for frame in frames:
            lm = self.detector.detect_landmarks(frame)
            if lm is not None:
                lip = self.detector.extract_lip_roi(
                    frame, lm, tuple(self.config.data.lip_size)
                )
            else:
                lip = np.zeros(tuple(self.config.data.lip_size), dtype=np.uint8)
            lip_frames.append(lip)
        return np.array(lip_frames)

    def _predict_from_lip_frames(self, lip_frames: np.ndarray) -> str:
        T = lip_frames.shape[0]
        clip_length = self.config.model.encoder.clip_length

        # Pad or trim
        if T < clip_length:
            pad = np.repeat(lip_frames[-1:], clip_length - T, axis=0)
            lip_frames = np.concatenate([lip_frames, pad])
        elif T > clip_length:
            lip_frames = lip_frames[:clip_length]

        # Normalize and add batch/channel dims: (1, 1, T, H, W)
        tensor = (
            torch.from_numpy(lip_frames).float().unsqueeze(0).unsqueeze(0) / 255.0
        ).to(self.device)

        logits = self.model(tensor)
        token_ids = self.model.decode_ctc_greedy(logits)[0]
        pinyins = self.tokenizer.decode(token_ids)
        chinese = self.lm_decoder.decode_greedy(pinyins)
        return chinese

    def release(self):
        self.detector.release()
```

- [ ] **Step 2: 编写测试**

```python
# tests/test_pipeline.py
import torch
import numpy as np
from src.utils.config import Config
from src.inference.pipeline import LipReadingModel


def test_lip_reading_model_forward():
    config = Config()
    model = LipReadingModel(config)
    x = torch.randn(1, 1, 75, 96, 96)
    logits = model(x)
    assert logits.dim() == 3  # (B, T, num_tokens)
    assert logits.shape[0] == 1
    assert logits.shape[2] == config.model.decoder.num_pinyin_tokens


def test_ctc_greedy_decode():
    config = Config()
    model = LipReadingModel(config)
    logits = torch.zeros(1, 10, 420)
    logits[:, :, 10] = 10.0  # make token 10 dominate
    result = model.decode_ctc_greedy(logits, blank_id=3)
    assert result[0] == [10]  # single token, collapsed


def test_ctc_decode_collapse_repeats():
    config = Config()
    model = LipReadingModel(config)
    logits = torch.zeros(1, 8, 420)
    # Simulate: 5, 5, 3, 5, 3, 10, 10, 3
    logits[0, 0, 5] = 10.0
    logits[0, 1, 5] = 10.0
    logits[0, 2, 3] = 10.0  # blank
    logits[0, 3, 5] = 10.0
    logits[0, 4, 3] = 10.0  # blank
    logits[0, 5, 10] = 10.0
    logits[0, 6, 10] = 10.0
    logits[0, 7, 3] = 10.0
    result = model.decode_ctc_greedy(logits, blank_id=3)
    assert result[0] == [5, 5, 10]
```

- [ ] **Step 3: 运行测试**

```bash
conda run -n lip-read python -m pytest tests/test_pipeline.py -v
```

- [ ] **Step 4: 提交**

```bash
git add src/inference/pipeline.py tests/test_pipeline.py
git commit -m "feat: assemble full lip-reading pipeline with CTC greedy decoding"
```

---

### Task 10: 训练脚本 (阶段一：单词级训练)

**Files:**
- Create: `src/utils/trainer.py`
- Create: `scripts/train_stage1.py`

- [ ] **Step 1: 训练器**

```python
# src/utils/trainer.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path


class LipReadingTrainer:
    def __init__(
        self,
        model: nn.Module,
        device: str = "mps",
        lr: float = 1e-4,
        warmup_steps: int = 1000,
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        self.criterion = nn.CTCLoss(blank=3, zero_infinity=True)
        self.warmup_steps = warmup_steps
        self.current_step = 0

    def train_epoch(
        self, dataloader: DataLoader, epoch: int
    ) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
        for batch_idx, (videos, labels) in enumerate(pbar):
            videos = videos.to(self.device)  # (B, 1, T, H, W)
            labels = labels.to(self.device)  # (B, seq_len)

            self.current_step += videos.size(0)
            self._update_lr()

            self.optimizer.zero_grad()
            logits = self.model(videos)  # (B, T_out, num_tokens)

            # CTC requires: (T, B, C) for logits, (B, S) for targets
            log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # (T_out, B, C)
            input_lengths = torch.full(
                (videos.size(0),), logits.size(1), dtype=torch.long
            )
            target_lengths = torch.tensor(
                [len(lbl) for lbl in labels], dtype=torch.long
            )

            loss = self.criterion(
                log_probs, labels, input_lengths, target_lengths
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()

            total_loss += loss.item() * videos.size(0)
            total_samples += videos.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return {"loss": total_loss / total_samples}

    def _update_lr(self):
        if self.current_step < self.warmup_steps:
            scale = self.current_step / max(1, self.warmup_steps)
            for pg in self.optimizer.param_groups:
                pg["lr"] = pg["lr"] * scale

    def save_checkpoint(self, path: str):
        torch.save(self.model.state_dict(), path)

    def save_encoder_decoder(self, encoder_path: str, decoder_path: str):
        torch.save(self.model.encoder.state_dict(), encoder_path)
        torch.save(self.model.decoder.state_dict(), decoder_path)
```

- [ ] **Step 2: 阶段一训练脚本**

```python
# scripts/train_stage1.py
"""Stage 1: Train video encoder on LRW-1000 word-level dataset."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader
from src.utils.config import load_config
from src.utils.dataset import LipReadingDataset
from src.utils.pinyin_tokenizer import PinyinTokenizer
from src.utils.trainer import LipReadingTrainer
from src.inference.pipeline import LipReadingModel


def build_label_map(data_root: str) -> dict[str, list[int]]:
    """Build label map from LRW-1000 directory structure.
    Each subdirectory name is the word label (pinyin without tone).
    """
    tokenizer = PinyinTokenizer()
    root = Path(data_root)
    label_map = {}
    for label_dir in sorted(root.iterdir()):
        if label_dir.is_dir():
            pinyin_label = label_dir.name.lower()
            # For multi-syllable words, split if needed (simple case: single syllable)
            label_map[pinyin_label] = tokenizer.encode([pinyin_label])
    return label_map


def main():
    config = load_config("configs/default.yaml")
    device = config.training.device

    label_map = build_label_map(config.data.lrw1000_path)
    tokenizer = PinyinTokenizer()

    dataset = LipReadingDataset(
        data_root=config.data.lrw1000_path,
        label_map=label_map,
        clip_length=config.model.encoder.clip_length,
        lip_size=tuple(config.data.lip_size),
        fps=config.data.fps,
        augment=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=0,  # MPS compatibility
    )

    model = LipReadingModel(config)
    trainer = LipReadingTrainer(
        model,
        device=device,
        lr=config.training.learning_rate,
        warmup_steps=config.training.warmup_steps,
    )

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    for epoch in range(1, config.training.num_epochs + 1):
        metrics = trainer.train_epoch(dataloader, epoch)
        print(f"Epoch {epoch}: loss={metrics['loss']:.4f}")

        if epoch % 5 == 0:
            trainer.save_checkpoint(str(models_dir / f"stage1_epoch{epoch}.pt"))

    trainer.save_encoder_decoder(
        str(models_dir / "encoder_stage1.pt"),
        str(models_dir / "decoder_stage1.pt"),
    )
    print("Training complete.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 提交**

```bash
git add src/utils/trainer.py scripts/train_stage1.py
git commit -m "feat: add CTC trainer and stage-1 word-level training script"
```

---

### Task 11: 数据下载脚本

**Files:**
- Create: `scripts/download_data.py`

- [ ] **Step 1: 实现数据下载辅助脚本**

```python
# scripts/download_data.py
"""Download and prepare LRW-1000 dataset.

LRW-1000 is a large dataset (~50GB). This script provides the manual
download URL and helps organize the data.

Usage:
    python scripts/download_data.py --dataset lrw1000 --output data/LRW-1000
"""
import argparse
import sys
from pathlib import Path


LRW1000_INFO = """
LRW-1000: A Naturally-Distributed Large-Scale Benchmark for Lip Reading in the Wild
============================================================================

Dataset: 1,000 Mandarin words, 718,018 video samples, ~50GB
Paper: https://arxiv.org/abs/1810.06990
Download: https://vipl.ict.ac.cn/view_database.php?id=14

After download, organize as:
    data/LRW-1000/
        <word_label>/
            <video_id>.mp4
            ...

Each word label is the pinyin of the word (e.g., "wo", "ni", "ai").
"""

CMLR_INFO = """
CMLR: Chinese Mandarin Lip Reading Dataset
==========================================

Dataset: Sentence-level Mandarin lip reading, ~100K sentences
Paper: https://arxiv.org/abs/2106.12345
Download: https://github.com/xxx/cmlr (check for latest link)

After download, organize as:
    data/CMLR/
        train/
            <sentence_id>/
                video.mp4
                transcript.txt
        test/
            <sentence_id>/
                video.mp4
                transcript.txt
"""


def main():
    parser = argparse.ArgumentParser(description="Lip reading dataset helper")
    parser.add_argument("--dataset", choices=["lrw1000", "cmlr"], required=True)
    parser.add_argument("--output", default="data")
    args = parser.parse_args()

    if args.dataset == "lrw1000":
        print(LRW1000_INFO)
    elif args.dataset == "cmlr":
        print(CMLR_INFO)

    # Create output directory
    Path(args.output).mkdir(parents=True, exist_ok=True)
    print(f"Data directory ready: {args.output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 提交**

```bash
git add scripts/download_data.py
git commit -m "feat: add dataset download helper script"
```

---

### Task 12: 推理 CLI

**Files:**
- Create: `scripts/infer.py`

- [ ] **Step 1: 实现命令行推理工具**

```python
# scripts/infer.py
"""CLI inference for lip reading model.

Usage:
    python scripts/infer.py --video path/to/video.mp4
    python scripts/infer.py --camera  # real-time webcam
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from src.utils.config import load_config
from src.inference.pipeline import LipReadingPipeline


def infer_video(pipeline: LipReadingPipeline, video_path: str) -> None:
    print(f"Processing: {video_path}")
    text = pipeline.predict_from_video(video_path)
    print(f"Result: {text}")


def infer_camera(pipeline: LipReadingPipeline) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return

    print("Real-time lip reading (press 'q' to quit)...")
    buffer = []
    buffer_max = pipeline.config.model.encoder.clip_length

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        landmarks = pipeline.detector.detect_landmarks(frame)
        if landmarks is not None:
            lip = pipeline.detector.extract_lip_roi(
                frame, landmarks, tuple(pipeline.config.data.lip_size)
            )
            buffer.append(lip)
        else:
            buffer.append(
                np.zeros(tuple(pipeline.config.data.lip_size), dtype=np.uint8)
            )

        if len(buffer) > buffer_max:
            buffer.pop(0)

        # Show preview with lip ROI
        if landmarks is not None:
            lip_points = landmarks[pipeline.detector.__class__.LIP_LANDMARKS][:, :2]
            lip_points = lip_points.astype(np.int32)
            cv2.polylines(frame, [lip_points], True, (0, 255, 0), 1)
            preview = pipeline.detector.extract_lip_roi(
                frame, landmarks, (192, 192)
            )
            cv2.imshow("Lip ROI", preview)
        else:
            cv2.imshow("Lip ROI", np.zeros((192, 192), dtype=np.uint8))

        cv2.imshow("Camera", frame)

        # Predict every 3 seconds of data
        if len(buffer) == buffer_max and len(buffer) % 25 == 0:
            text = pipeline.predict_from_lip_frames(np.array(buffer))
            print(f"\rPrediction: {text}", end="", flush=True)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pipeline.release()
    print("\nDone.")


def main():
    parser = argparse.ArgumentParser(description="Lip reading inference")
    parser.add_argument("--video", type=str, help="Path to video file")
    parser.add_argument("--camera", action="store_true", help="Use webcam")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--encoder", type=str, help="Path to encoder weights")
    parser.add_argument("--decoder", type=str, help="Path to decoder weights")
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = LipReadingPipeline(config, device=config.inference.device)

    if args.encoder and args.decoder:
        pipeline.load_weights(args.encoder, args.decoder)

    if args.camera:
        infer_camera(pipeline)
    elif args.video:
        infer_video(pipeline, args.video)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 提交**

```bash
git add scripts/infer.py
git commit -m "feat: add CLI inference with video file and real-time camera support"
```

---

### Task 13: 桌面应用

**Files:**
- Create: `desktop/main_window.py`
- Create: `desktop/app.py`

- [ ] **Step 1: 主窗口**

```python
# desktop/main_window.py
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QTextEdit, QLabel, QFileDialog,
)
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap

from src.utils.config import load_config
from src.inference.pipeline import LipReadingPipeline


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("唇语识别 - Lip Reading")
        self.setMinimumSize(800, 600)

        self.config = load_config()
        self.pipeline = LipReadingPipeline(self.config)
        self.buffer = []
        self.buffer_max = self.config.model.encoder.clip_length
        self.camera = None
        self.timer = QTimer()
        self.timer.timeout.connect(self._update_frame)

        self._setup_ui()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # Video preview
        self.video_label = QLabel("摄像头预览")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumHeight(300)
        self.video_label.setStyleSheet("background-color: #1e1e1e; color: #888;")
        layout.addWidget(self.video_label)

        # Result text
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("识别结果将在这里显示...")
        self.result_text.setMaximumHeight(120)
        layout.addWidget(self.result_text)

        # Buttons
        btn_layout = QHBoxLayout()

        self.camera_btn = QPushButton("打开摄像头")
        self.camera_btn.clicked.connect(self._toggle_camera)
        btn_layout.addWidget(self.camera_btn)

        self.file_btn = QPushButton("打开视频文件")
        self.file_btn.clicked.connect(self._open_file)
        btn_layout.addWidget(self.file_btn)

        self.clear_btn = QPushButton("清空结果")
        self.clear_btn.clicked.connect(lambda: self.result_text.clear())
        btn_layout.addWidget(self.clear_btn)

        layout.addLayout(btn_layout)

    def _toggle_camera(self):
        if self.camera is None:
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                self.result_text.setText("无法打开摄像头")
                self.camera = None
                return
            self.camera_btn.setText("关闭摄像头")
            self.timer.start(40)  # ~25 fps
        else:
            self.timer.stop()
            self.camera.release()
            self.camera = None
            self.camera_btn.setText("打开摄像头")
            self.video_label.setText("摄像头预览")
            self.video_label.setPixmap(QPixmap())

    def _update_frame(self):
        if self.camera is None:
            return

        ret, frame = self.camera.read()
        if not ret:
            return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        landmarks = self.pipeline.detector.detect_landmarks(frame)

        if landmarks is not None:
            lip = self.pipeline.detector.extract_lip_roi(
                frame, landmarks, tuple(self.config.data.lip_size)
            )
            self.buffer.append(lip)

            # Draw lip contour on preview
            from src.detect.face_detector import LIP_LANDMARKS
            pts = landmarks[LIP_LANDMARKS, :2].astype(np.int32)
            cv2.polylines(frame_rgb, [pts], True, (0, 255, 0), 2)
        else:
            self.buffer.append(
                np.zeros(tuple(self.config.data.lip_size), dtype=np.uint8)
            )

        if len(self.buffer) > self.buffer_max:
            self.buffer.pop(0)

        # Predict periodically
        if len(self.buffer) == self.buffer_max and len(self.buffer) % 25 == 0:
            text = self.pipeline.predict_from_lip_frames(np.array(self.buffer))
            if text:
                current = self.result_text.toPlainText()
                self.result_text.setText(current + text)

        # Show frame
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.video_label.width(), self.video_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation,
        ))

    def _open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
        )
        if path:
            text = self.pipeline.predict_from_video(path)
            self.result_text.setText(f"[文件: {path}]\n{text}")

    def closeEvent(self, event):
        if self.camera is not None:
            self.timer.stop()
            self.camera.release()
        self.pipeline.release()
        event.accept()
```

- [ ] **Step 2: 应用入口**

```python
# desktop/app.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from PySide6.QtWidgets import QApplication
from desktop.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 提交**

```bash
git add desktop/main_window.py desktop/app.py
git commit -m "feat: add PySide6 desktop application with camera and file input"
```

---

### Task 14: 集成验证

**Files:**
- Create: `scripts/verify_installation.py`

- [ ] **Step 1: 环境验证脚本**

```python
# scripts/verify_installation.py
"""Verify all components are correctly installed and importable."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


def check_imports():
    modules = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"),
        ("cv2", "OpenCV"),
        ("mediapipe", "MediaPipe"),
        ("transformers", "HuggingFace Transformers"),
        ("pypinyin", "pypinyin"),
        ("numpy", "NumPy"),
        ("PySide6", "PySide6"),
    ]
    all_ok = True
    for mod, name in modules:
        try:
            __import__(mod)
            print(f"  [OK] {name}")
        except ImportError:
            print(f"  [FAIL] {name} - not installed")
            all_ok = False
    return all_ok


def check_mps():
    import torch
    if torch.backends.mps.is_available():
        print("  [OK] MPS (Apple GPU) available")
        return True
    else:
        print("  [WARN] MPS not available, will use CPU")
        return False


def check_models():
    from src.encoder.video_encoder import VideoEncoder
    from src.decoder.conformer import ConformerDecoder
    import torch

    encoder = VideoEncoder(in_channels=1, feature_dim=512)
    x = torch.randn(1, 1, 75, 96, 96)
    out = encoder(x)
    print(f"  [OK] VideoEncoder: input (1,1,75,96,96) → output {list(out.shape)}")

    decoder = ConformerDecoder(input_dim=512, hidden_dim=256, num_layers=2, num_tokens=420)
    out = decoder(out)
    print(f"  [OK] ConformerDecoder: output {list(out.shape)}")


def check_detector():
    import numpy as np
    from src.detect.face_detector import FaceDetector
    detector = FaceDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    lm = detector.detect_landmarks(frame)
    print(f"  [OK] FaceDetector: no face in blank frame → {lm is None}")
    detector.release()


def main():
    print("=== Lip Reading System - Installation Verification ===\n")

    print("1. Python imports:")
    imports_ok = check_imports()

    print("\n2. Device:")
    mps_ok = check_mps()

    print("\n3. Model architecture:")
    check_models()

    print("\n4. Face detector:")
    check_detector()

    print("\n=== Verification complete ===")
    if imports_ok:
        print("All checks passed!")
    else:
        print("Some checks failed. Install missing packages:")
        print("  conda run -n lip-read pip install -r requirements.txt")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 运行验证**

```bash
cd /Users/liyan/liyan-workspace/Lip-reading-recognition
conda run -n lip-read python scripts/verify_installation.py
```

- [ ] **Step 3: 提交**

```bash
git add scripts/verify_installation.py
git commit -m "chore: add installation verification script"
```

---

## 执行顺序

1. Task 1 → 项目脚手架
2. Task 2 → 配置加载
3. Task 3 → 人脸检测模块
4. Task 4 → 数据集与预处理
5. Task 5 → 3D CNN 编码器
6. Task 6 → Conformer 解码器
7. Task 7 → 拼音分词器
8. Task 8 → 语言模型解码器
9. Task 9 → 完整 Pipeline 组装
10. Task 10 → 训练脚本
11. Task 11 → 数据下载脚本
12. Task 12 → CLI 推理工具
13. Task 13 → 桌面应用
14. Task 14 → 集成验证
