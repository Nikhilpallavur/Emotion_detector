"""
face_app.py

A minimal, modern desktop app (PySide6 + OpenCV + fer) for real-time face detection and
facial expression labeling. Includes an "Upload Image" popup for testing images.

Author: ChatGPT (GPT-5 Thinking mini)
Date: 2025-11-11

Requirements:
- PySide6
- opencv-python
- numpy
- Pillow
- fer

Install:
    pip install PySide6 opencv-python numpy Pillow fer

Notes:
- The app uses OpenCV's VideoCapture for webcam frames and the 'fer' package for emotion detection.
- 'fer' internally does face detection (and can be slower than raw Haar cascades for many faces).
  For speed, frames are resized before passing to the detector.
- Desktop OS camera permissions are platform-managed; this app asks the user inside the UI
  and handles failure to open the camera.
"""

import sys
import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageQt
from fer.fer import FER  # Emotion recognition library
from PySide6.QtWidgets import QSizePolicy 


from PySide6.QtCore import QMutex, Qt, QThread, QTimer, Signal, Slot, QSize, QRect, QPropertyAnimation
from PySide6.QtGui import QAction, QIcon, QImage, QPixmap, QPainter, QColor, QFont, QPen
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QHBoxLayout,
    QMessageBox,
    QFileDialog,
    QDialog,
    QTextEdit,
    QGraphicsDropShadowEffect,
)

# --------------------
# Detection / Model
# --------------------


@dataclass
class FaceResult:
    """Result for a single detected face."""
    box: Tuple[int, int, int, int]  # x, y, w, h
    emotion: str
    score: float


class EmotionDetector:
    """
    Wraps FER detector to provide emotion labels for frames.
    Uses FER (https://pypi.org/project/fer/) for recognition.
    """

    def __init__(self, mtcnn: bool = False):
        """
        Initialize the detector.

        :param mtcnn: if True uses MTCNN for face detection inside fer (more accurate, slower).
        """
        # Initialize FER detector. Keeping mtcnn off by default for speed.
        self.detector = FER(mtcnn=mtcnn)

    def detect_frame(self, frame: np.ndarray, resize_width: int = 640) -> List[FaceResult]:
        """
        Detect faces and emotions in a BGR OpenCV frame.

        :param frame: BGR image from OpenCV.
        :param resize_width: resize width (maintains aspect) to speed up detection.
        :return: list of FaceResult objects.
        """
        # Convert BGR to RGB for fer
        original_h, original_w = frame.shape[:2]
        scale = 1.0
        if original_w > resize_width:
            scale = resize_width / original_w
            resized = cv2.resize(frame, (int(original_w * scale), int(original_h * scale)))
        else:
            resized = frame.copy()

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # FER's detect_emotions returns a list of dicts with 'box' and 'emotions'
        try:
            results = self.detector.detect_emotions(rgb)
        except Exception as exc:
            # Unexpected detector error: return empty and let caller handle
            print(f"[EmotionDetector] Error running FER.detect_emotions: {exc}")
            return []

        face_results: List[FaceResult] = []
        for r in results:
            x, y, w, h = r["box"]
            # map coordinates back to original size
            if scale != 1.0:
                x = int(x / scale)
                y = int(y / scale)
                w = int(w / scale)
                h = int(h / scale)

            # get top emotion and its score
            emotions = r.get("emotions", {})
            if emotions:
                top_emotion = max(emotions.items(), key=lambda x: x[1])
                emotion_label = top_emotion[0]
                score = float(top_emotion[1])
            else:
                emotion_label = "neutral"
                score = 0.0

            face_results.append(FaceResult(box=(x, y, w, h), emotion=emotion_label, score=score))

        return face_results

    def detect_image(self, pil_image: Image.Image) -> List[FaceResult]:
        """
        Detect faces/emotions in a PIL Image (RGB).

        :param pil_image: PIL Image (RGB)
        :return: list of FaceResult
        """
        frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        return self.detect_frame(frame)


# --------------------
# Camera Thread
# --------------------


class CameraThread(QThread):
    """
    Thread that captures frames from the default webcam and emits them as QImage
    after overlaying bounding boxes/labels (or raw frames for UI to paint).
    """
    frame_ready = Signal(np.ndarray)  # Emitted with BGR numpy array

    def __init__(self, device_index: int = 0, parent=None):
        super().__init__(parent)
        self._device_index = device_index
        self._running = False
        self.mutex = QMutex()
        self.cap = None

    def run(self):
        """Open camera and push frames until stopped."""
        try:
            self.cap = cv2.VideoCapture(self._device_index, cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY)
            # Set resolution hints (may or may not be honored)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            if not self.cap.isOpened():
                raise RuntimeError("Could not open webcam.")
        except Exception as exc:
            print(f"[CameraThread] Error opening camera: {exc}")
            self.frame_ready.emit(None)
            return

        self._running = True
        # Aim for ~20-25 FPS capture loop
        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                # camera read error
                print("[CameraThread] failed to read frame from camera.")
                time.sleep(0.1)
                continue
            # Emit raw BGR frame for processing in main thread
            self.frame_ready.emit(frame)
            # small sleep to reduce CPU usage
            time.sleep(0.02)

        # cleanup
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cap = None

    def stop(self):
        """Stop the capture loop and wait for thread to finish."""
        self._running = False
        self.wait(1000)


# --------------------
# Image Popup Dialog
# --------------------


class ImagePopup(QDialog):
    """
    Popup dialog for "Try with Image" -> upload and analyze.
    """

    def __init__(self, detector: EmotionDetector, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Try with Image")
        self.detector = detector
        self.setMinimumSize(700, 500)
        self.setModal(True)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout()
        self.setLayout(layout)

        self.instructions = QLabel("Upload an image and the app will detect faces and expressions.")
        self.instructions.setWordWrap(True)
        layout.addWidget(self.instructions)

        btn_layout = QHBoxLayout()
        self.upload_btn = QPushButton("Upload Image")
        self.upload_btn.setCursor(Qt.PointingHandCursor)
        self.upload_btn.clicked.connect(self.on_upload)
        btn_layout.addWidget(self.upload_btn)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        btn_layout.addWidget(spacer)
        layout.addLayout(btn_layout)

        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumHeight(320)
        self.preview_label.setStyleSheet("background: #fafafa; border-radius: 10px;")
        layout.addWidget(self.preview_label)

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("Detection results will appear here.")
        layout.addWidget(self.result_text)

        # Close button area
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        close_btn.setMaximumWidth(120)
        close_btn.setCursor(Qt.PointingHandCursor)
        layout.addWidget(close_btn, alignment=Qt.AlignRight)

        # Style
        self.setStyleSheet(
            """
            QPushButton {
                background: #f0f4ff;
                border: 1px solid #d9e2ff;
                border-radius: 8px;
                padding: 8px 12px;
                font-weight: 600;
            }
            QPushButton:hover { transform: scale(1.02); }
            QTextEdit {
                background: #ffffff;
                border-radius: 8px;
                padding: 8px;
            }
            """
        )

    @Slot()
    def on_upload(self):
        """Open file dialog and analyze the selected image."""
        path, _ = QFileDialog.getOpenFileName(self, "Select image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return

        try:
            img = Image.open(path).convert("RGB")
        except Exception as exc:
            QMessageBox.warning(self, "Invalid image", f"Failed to open image: {exc}")
            return

        # Show preview
        qim = ImageQt.ImageQt(img)
        pix = QPixmap.fromImage(qim).scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(pix)

        # Detect faces/emotions
        try:
            faces = self.detector.detect_image(img)
        except Exception as exc:
            self.result_text.setPlainText(f"Error analyzing image: {exc}")
            return

        if not faces:
            self.result_text.setPlainText("No face available.")
            return

        # Compose result text: for each face, label and score
        lines = []
        for i, f in enumerate(faces, start=1):
            lines.append(f"Face {i}: {f.emotion} (score: {f.score:.2f})  box: {f.box}")
        self.result_text.setPlainText("\n".join(lines))


# --------------------
# Main Window / UI
# --------------------


class CameraView(QLabel):
    """
    Widget that displays frames (QImage) and overlays boxes and labels.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: #101218; border-radius: 0px;")
        self._pixmap = None
        self._overlay_items: List[FaceResult] = []

    def set_frame(self, frame_bgr: np.ndarray, overlays: List[FaceResult] = None):
        """
        Convert BGR frame to QPixmap and store overlays.

        :param frame_bgr: BGR image
        :param overlays: list of FaceResult to draw
        """
        if frame_bgr is None:
            self.setText("Camera not available")
            return

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimage = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimage)
        self._pixmap = pix
        self._overlay_items = overlays or []
        # Scale pixmap to widget size while preserving aspect ratio
        self.repaint()

    def paintEvent(self, event):
       """Custom paint: single smooth box per face with emotion-colored border and inline text."""
       painter = QPainter(self)
       rect = self.rect()
       painter.fillRect(rect, QColor("#0f1720"))
   
       if not self._pixmap:
           painter.setPen(QColor("#d1d5db"))
           painter.drawText(rect, Qt.AlignCenter, "Camera feed will appear here.")
           return
   
       # Draw camera frame
       scaled = self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
       x_offset = (self.width() - scaled.width()) // 2
       y_offset = (self.height() - scaled.height()) // 2
       painter.drawPixmap(x_offset, y_offset, scaled)
   
       # Scale factors for face boxes
       pix_w, pix_h = self._pixmap.width(), self._pixmap.height()
       sx = scaled.width() / pix_w
       sy = scaled.height() / pix_h
   
       # Define emotion colors
       emotion_colors = {
           "happy": QColor("#22c55e"),     # green
           "sad": QColor("#3b82f6"),       # blue
           "angry": QColor("#ef4444"),     # red
           "neutral": QColor("#9ca3af"),   # gray
           "surprised": QColor("#facc15"), # yellow
           "fear": QColor("#a855f7"),      # purple
           "disgust": QColor("#14b8a6"),   # teal
       }
   
       font = QFont("Helvetica Neue", 12, QFont.Medium)
       painter.setFont(font)
       painter.setRenderHint(QPainter.Antialiasing)
   
       for face in self._overlay_items:
           bx, by, bw, bh = face.box
           rx = int(x_offset + bx * sx)
           ry = int(y_offset + by * sy)
           rw = int(bw * sx)
           rh = int(bh * sy)
   
           color = emotion_colors.get(face.emotion.lower(), QColor("#94a3b8"))
           color.setAlpha(220)
   
           # Draw border with emotion color
           pen = QPen(color)
           pen.setWidth(3)
           painter.setPen(pen)
           painter.drawRoundedRect(rx, ry, rw, rh, 10, 10)
   
           # Draw text label with background in top-left of box
           percentage = face.score * 100 
           text = f"{face.emotion.capitalize()} ({percentage:.0f}%)"
           
           # Calculate text size for background rectangle
           text_rect = painter.fontMetrics().boundingRect(text)
           padding = 8
           text_bg_width = text_rect.width() + padding * 2
           text_bg_height = text_rect.height() + padding
           
           # Position text background in top-left corner of face box
           text_bg_x = rx
           text_bg_y = ry
           
           # Draw text background (same color as box border but slightly darker)
           bg_color = QColor(color)
           bg_color.setAlpha(240)  # More opaque for better readability
           painter.setBrush(bg_color)
           painter.setPen(QPen(bg_color))  # No border for background
           painter.drawRoundedRect(text_bg_x, text_bg_y, text_bg_width, text_bg_height, 6, 6)
           
           # Draw text (white for contrast)
           painter.setPen(QColor("#ffffff"))
           painter.drawText(text_bg_x + padding, text_bg_y + text_bg_height - padding - 2, text)
           
class MainWindow(QWidget):
    """
    Main application window. Shows a centered Start button and transitions to
    full-screen camera view after permission/starting the camera.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face & Expression Detector")
        self.setMinimumSize(900, 600)

        # Detector & camera
        self.detector = EmotionDetector(mtcnn=False)
        self.camera_thread = CameraThread()
        self.camera_thread.frame_ready.connect(self.on_frame_ready)

        # Runtime state
        self.running = False
        self.latest_overlays: List[FaceResult] = []

        # Build UI
        self._setup_ui()

        # Timer to run detection less frequently than camera framerate for efficiency
        self._analyze_timer = QTimer(self)
        self._analyze_timer.setInterval(250)  # analyze ~4 times per second
        self._analyze_timer.timeout.connect(self._perform_detection)
        self._last_frame = None

    def _setup_ui(self):
        self.main_layout = QVBoxLayout()
        self.setLayout(self.main_layout)
        self.main_layout.setContentsMargins(18, 18, 18, 18)

        # Top bar with Try with Image button (right)
        top_bar = QHBoxLayout()
        title = QLabel("Live Face & Expression")
        title.setStyleSheet("font-size: 18px; font-weight: 700; color: #0b1220;")
        top_bar.addWidget(title)
        top_bar.addStretch(1)

        self.try_image_btn = QPushButton("Try with Image")
        self.try_image_btn.setCursor(Qt.PointingHandCursor)
        self.try_image_btn.clicked.connect(self.open_image_popup)
        self.try_image_btn.setFixedHeight(36)
        top_bar.addWidget(self.try_image_btn)
        self.main_layout.addLayout(top_bar)

        # Main content area
        self.stack = QWidget()
        self.stack_layout = QVBoxLayout()
        self.stack.setLayout(self.stack_layout)
        self.main_layout.addWidget(self.stack, 1)

        # Landing screen (start button centered)
        self.landing = QWidget()
        landing_layout = QVBoxLayout()
        self.landing.setLayout(landing_layout)
        landing_layout.addStretch(1)
        self.start_btn = QPushButton("Start")
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setFixedSize(200, 60)
        self.start_btn.setStyleSheet(
            """
            QPushButton {
                background: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:0, stop:0 #dbeafe, stop:1 #bfdbfe);
                border-radius: 14px;
                font-size: 20px;
                font-weight: 700;
            }
            QPushButton:hover { transform: scale(1.03); }
            """
        )
        self.start_btn.clicked.connect(self.on_start_clicked)
        landing_layout.addWidget(self.start_btn, alignment=Qt.AlignCenter)
        landing_layout.addStretch(2)

        self.stack_layout.addWidget(self.landing)

        # Camera view (hidden until start)
        self.camera_widget = QWidget()
        cam_layout = QVBoxLayout()
        self.camera_widget.setLayout(cam_layout)

        self.camera_view = CameraView()
        cam_layout.addWidget(self.camera_view, 1)

        # bottom controls
        controls = QHBoxLayout()
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setCursor(Qt.PointingHandCursor)
        self.stop_btn.clicked.connect(self.on_stop_clicked)
        self.stop_btn.setFixedWidth(120)
        controls.addWidget(self.stop_btn, alignment=Qt.AlignLeft)

        controls.addStretch(1)
        cam_layout.addLayout(controls)

        self.stack_layout.addWidget(self.camera_widget)
        self.camera_widget.hide()  # start hidden

        # Soft styling for main window
        self.setStyleSheet(
            """
            QWidget { background: #f6f8fb; color: #0b1220; font-family: "Segoe UI", Roboto, Arial; }
            QLabel { color: #0b1220; }
            """
        )

        # Drop shadow for the Start button to give a modern feel
        shadow = QGraphicsDropShadowEffect(self.start_btn)
        shadow.setBlurRadius(18)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(0, 0, 0, 60))
        self.start_btn.setGraphicsEffect(shadow)

    @Slot()
    def on_start_clicked(self):
        """Ask permission (informational) and start camera."""
        # In desktop apps, camera permission normally belongs to OS. We ask the user inside the UI.
        reply = QMessageBox.question(
            self,
            "Camera Permission",
            "Allow this application to access the camera?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        # Start camera thread
        # Try to start camera and handle errors
        self.camera_thread.start()
        # Small delay to allow camera thread to try to open camera; we'll check via the first frame signal
        # Show camera widget and hide landing
        self.landing.hide()
        self.camera_widget.show()
        self.showFullScreen()  # make the camera view full-screen as requested
        self.running = True

        # Start analyze timer (actual fallback if no frames yet)
        self._analyze_timer.start()

    @Slot()
    def on_stop_clicked(self):
        """Stop the camera and return to landing screen."""
        self._analyze_timer.stop()
        self.camera_thread.stop()
        self.running = False
        self.camera_widget.hide()
        self.landing.show()
        # exit full screen
        self.showNormal()
        self.latest_overlays = []
        self.camera_view.set_frame(np.zeros((480, 640, 3), dtype=np.uint8), [])
        # Hide possible image popup state — nothing else to do

    @Slot(np.ndarray)
    def on_frame_ready(self, frame: np.ndarray):
        """
        Called when CameraThread emits a new frame.
        We'll store latest frame and display an annotated view updated from latest overlays.
        """
        if frame is None:
            # camera open failure (CameraThread emitted None)
            QMessageBox.critical(self, "Camera Error", "Unable to access camera. Please check permissions and device.")
            self.on_stop_clicked()
            return
        
        # store latest frame for analysis
        self._last_frame = frame
    
        # Just pass the raw frame and overlays to camera_view - let paintEvent handle the drawing
        self.camera_view.set_frame(frame, self.latest_overlays)

    def _perform_detection(self):
        """Run emotion detection on the latest frame at intervals defined by analyze timer."""
        if self._last_frame is None:
            return

        try:
            faces = self.detector.detect_frame(self._last_frame, resize_width=800)
        except Exception as exc:
            print(f"[MainWindow] detection error: {exc}")
            faces = []

        # For speed: keep only faces with a minimum score
        filtered = [f for f in faces]
        # Update overlays
        self.latest_overlays = filtered

    @Slot()
    def open_image_popup(self):
        """Open the image upload/analyze popup."""
        dlg = ImagePopup(self.detector, self)
        dlg.exec_()

    def closeEvent(self, event):
        """Ensure threads are stopped on exit."""
        if self.camera_thread.isRunning():
            self.camera_thread.stop()
        event.accept()


# --------------------
# Main entry point
# --------------------


def main():
    """Run the application."""
    app = QApplication(sys.argv)
    # App styling: set a soft palette
    app.setStyleSheet(
        """
        QMainWindow, QWidget {
            background: #f6f8fb;
        }
        """
    )

    main_win = MainWindow()
    main_win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
