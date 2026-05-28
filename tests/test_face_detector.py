import numpy as np
from src.detect.face_detector import FaceDetector, LIP_LANDMARKS


def test_extract_lip_roi_no_face():
    detector = FaceDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    fake_landmarks = np.zeros((468, 3))
    fake_landmarks[LIP_LANDMARKS, 0] = 300
    fake_landmarks[LIP_LANDMARKS, 1] = 200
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
