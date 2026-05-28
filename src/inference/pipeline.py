import torch
import torch.nn as nn
import numpy as np
from src.encoder.video_encoder import VideoEncoder
from src.decoder.conformer import ConformerDecoder
from src.detect.face_detector import FaceDetector
from src.lm.pinyin_decoder import PinyinToChineseDecoder
from src.utils.pinyin_tokenizer import PinyinTokenizer
from src.utils.video_utils import load_video_frames
from src.utils.config import Config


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, T, H, W) → (B, T_out, num_tokens)"""
        features = self.encoder(x)
        logits = self.decoder(features)
        return logits

    @torch.no_grad()
    def decode_ctc_greedy(self, logits: torch.Tensor, blank_id: int = 3) -> list[list[int]]:
        """CTC greedy decoding: collapse repeated tokens, remove blanks."""
        preds = logits.argmax(dim=-1)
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
        self.lm_decoder = None  # lazy init

    def _init_lm(self):
        if self.lm_decoder is None:
            self.lm_decoder = PinyinToChineseDecoder(
                beam_size=self.config.model.lm.beam_size, device=self.device
            )

    def load_weights(self, encoder_path: str, decoder_path: str):
        self.model.encoder.load_state_dict(
            torch.load(encoder_path, map_location=self.device)
        )
        self.model.decoder.load_state_dict(
            torch.load(decoder_path, map_location=self.device)
        )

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

        if T < clip_length:
            pad = np.repeat(lip_frames[-1:], clip_length - T, axis=0)
            lip_frames = np.concatenate([lip_frames, pad])
        elif T > clip_length:
            lip_frames = lip_frames[:clip_length]

        tensor = (
            torch.from_numpy(lip_frames).float().unsqueeze(0).unsqueeze(0) / 255.0
        ).to(self.device)

        logits = self.model(tensor)
        token_ids = self.model.decode_ctc_greedy(logits)[0]
        pinyins = self.tokenizer.decode(token_ids)

        self._init_lm()
        chinese = self.lm_decoder.decode_greedy(pinyins)
        return chinese

    def release(self):
        self.detector.release()
