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
from src.detect.face_detector import LIP_LANDMARKS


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

        self.video_label = QLabel("摄像头预览")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumHeight(300)
        self.video_label.setStyleSheet("background-color: #1e1e1e; color: #888;")
        layout.addWidget(self.video_label)

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("识别结果将在这里显示...")
        self.result_text.setMaximumHeight(120)
        layout.addWidget(self.result_text)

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
            self.timer.start(40)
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

            pts = landmarks[LIP_LANDMARKS, :2].astype(np.int32)
            cv2.polylines(frame_rgb, [pts], True, (0, 255, 0), 2)
        else:
            self.buffer.append(
                np.zeros(tuple(self.config.data.lip_size), dtype=np.uint8)
            )

        if len(self.buffer) > self.buffer_max:
            self.buffer.pop(0)

        if len(self.buffer) == self.buffer_max and len(self.buffer) % 25 == 0:
            text = self.pipeline.predict_from_lip_frames(np.array(self.buffer))
            if text:
                current = self.result_text.toPlainText()
                self.result_text.setText(current + text)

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
