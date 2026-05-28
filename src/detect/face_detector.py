import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# MediaPipe Face Mesh lip landmark indices (outer + inner lip, 478-point model)
LIP_LANDMARKS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409,
    270, 269, 267, 0, 37, 39, 40, 185,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415,
    310, 311, 312, 13, 82, 81, 80, 191,
]

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


class FaceDetector:
    def __init__(self, min_detection_confidence: float = 0.5):
        model_path = _ensure_model()
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect_landmarks(self, frame: np.ndarray) -> np.ndarray | None:
        """Return (N, 3) landmark array or None if no face detected."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        h, w = frame.shape[:2]
        landmarks = result.face_landmarks[0]
        return np.array([(lm.x * w, lm.y * h, lm.z * w) for lm in landmarks])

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
        self.landmarker.close()
