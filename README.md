# Face & Expression Detector

A modern desktop application for real-time face detection and facial expression recognition using your system’s camera.

## Overview

The application detects faces in real time and identifies emotions such as happy, sad, angry, neutral, surprised, etc.
It also supports uploading images for emotion detection without using the camera.

Built with:

* Python 3.11+
* PySide6 (for UI)
* OpenCV (for camera)
* FER (for facial emotion recognition)
* Pillow and NumPy

---

## 1. Prerequisites

### Windows

Check your Python version:

```bash
python --version
```

If not installed, download and install Python 3.11+ from [python.org/downloads](https://www.python.org/downloads/windows/).
During installation, enable the checkbox “Add Python to PATH”.

### macOS

Install Python 3.11 using Homebrew:

```bash
brew install python@3.11
python3.11 --version
```

If you don’t have Homebrew installed:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

---

## 2. Clone or Download

Clone the project:

```bash
git clone https://github.com/<your-username>/face_emotion_detector.git
cd face_emotion_detector
```

Or download the ZIP file and extract it.

---

## 3. Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS

```bash
python3.11 -m venv venv
source venv/bin/activate
```

You should now see `(venv)` in your terminal prompt.

---

## 4. Install Dependencies

### macOS

```bash
pip install --upgrade pip
pip install PySide6==6.8.0.2 opencv-python==4.9.0.80 numpy Pillow fer
```

### Windows

```bash
pip install --upgrade pip
pip install PySide6 opencv-python numpy Pillow fer
```

If `PySide6` fails to install on macOS due to version compatibility, try reinstalling Python 3.11 explicitly and recreate the environment.

---

## 5. Run the Application

### Windows

```bash
python face_app.py
```

### macOS

```bash
python3 face_app.py
```

---

## 6. Usage

1. Launch the app.
2. Click “Start” to allow camera access.
3. Faces and emotions will appear in real time with color-coded bounding boxes.
4. To test an image:

   * Click “Try with Image” in the top-right corner.
   * Select an image file (JPG, PNG, or BMP).
   * The app displays detected faces and emotion labels.

---

## 7. Troubleshooting

| Issue                  | Possible Fix                                                                                       |
| ---------------------- | -------------------------------------------------------------------------------------------------- |
| Camera not opening     | Ensure no other app (Zoom, Teams, etc.) is using the camera.                                       |
| “FER not found”        | Install manually: `pip install fer`                                                                |
| “PySide6 not found”    | Install manually: `pip install PySide6`                                                            |
| macOS permission error | Open “System Preferences → Security & Privacy → Camera” and allow access for Terminal or your IDE. |

---

## 8. Folder Structure

```
face_emotion_detector/
├── face_app.py
├── README.md
├── venv/                  # Virtual environment (excluded from version control)
└── assets/                # Optional folder for local resources
```

---

## 9. Developer Notes

* The camera runs in a background thread for smooth UI performance.
* The `CameraView` class handles all real-time drawing using QPainter.
* Emotion colors are defined in the `emotion_colors` dictionary in `face_app.py`.
* You can modify the `paintEvent()` method to change how overlays are rendered.

---

## 10. Exit and Cleanup

Deactivate the virtual environment when finished:

### Windows

```bash
deactivate
```

### macOS

```bash
deactivate
```

