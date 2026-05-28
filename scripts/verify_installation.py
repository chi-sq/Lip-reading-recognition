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
