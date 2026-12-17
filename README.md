# MeshSwap-Video (`credit-Arpit09`)

![MeshSwap-Video 68-Point Facial Mesh Face Swap](assets/banner.jpg)

**MeshSwap-Video** is a 100% local, zero-API-key AI face-swap & restoration pipeline (and portable AI agent skill) for videos and images. It runs entirely on-device using ONNX Runtime, OpenCV, and `ffmpeg`—built and tested on both desktop Linux and Android Termux (`aarch64`).

> **Credit:** `credit-Arpit09` (automatically displayed in every CLI task, status JSON, and live monitor UI).

---

## Key Features

- **Zero-Wobble 68-Point Facial Mesh (`2dfan4.onnx`)**: Pass 1 tracks 68 landmarks per frame and applies shot-aware, velocity-adaptive zero-phase temporal smoothing—eliminating vertical/horizontal jitter without lagging on fast head turns.
- **Anti-Overlap Semantic Masking (`bisenet_resnet_34.onnx` + `dfl_xseg.onnx`)**:
  - Intersects a yaw-aware 68-point jawline/brow hull with BiSeNet semantic face classes (skin, brows, eyes, nose, lips—excluding hair, glasses, ears, neck, and clothing) and XSeg occlusion masking (preserving hands, microphones, and hair bangs).
  - Uses **4-level Laplacian pyramid blending** so high-frequency details never ghost/overlap while skin tone and shadows blend smoothly.
- **Color & B&W Lighting Match**: Automatic LAB color transfer with grayscale detection so swapped faces match warm studio lights, cool shadows, or black-and-white footage seamlessly.
- **Face Restoration (`gfpgan_1.4.onnx` / `gpen_bfr_256.onnx`)**: Sharpens eyes, teeth, skin texture, and facial details.
- **Crash-Safe Frame Checkpointing & Resume**: Video frames are checkpointed atomically to `*.frames/` and resumed automatically if interrupted, then muxed with the original audio via `ffmpeg`.
- **Live 1-Second Web Monitor (`live_monitor_server.py`)**: Real-time browser dashboard displaying current stage, frames completed, live ETA countdown, CPU%, and RAM.

---

## Pipeline Overview

1. **Pass 1 (`scripts/swap.py`)**: Face detection (`scrfd_2.5g.onnx` / `retinaface_10g.onnx`) + target identity lock (`arcface_w600k_r50.onnx`) + 68-point mesh tracking (`2dfan4.onnx`) + shot-aware temporal stabilization.
2. **Pass 2 (`scripts/swap.py`)**: Neural face swap (`inswapper_128.onnx`) + yaw-aware hull & semantic parsing (`bisenet_resnet_34.onnx`) + occlusion mask (`dfl_xseg.onnx`) + LAB color transfer + enhancement (`gfpgan_1.4.onnx` or `gpen_bfr_256.onnx`) + 4-level Laplacian pyramid blend + `ffmpeg` audio muxing.

---

## Prerequisites & What Needs to Be Downloaded

### 1. System Tools & Python Packages

#### Linux / macOS / Windows
- **Python 3.10+** and **`ffmpeg`** (`apt install ffmpeg` / `brew install ffmpeg`)
- **`curl`** (for downloading ONNX models)
- Python dependencies:

```bash
pip install -r requirements.txt
```

#### Android (Termux `aarch64`)
Install prebuilt Termux packages (no compiler build needed):

```bash
pkg install -y python ffmpeg curl python-onnxruntime opencv-python python-opencv-python python-numpy python-pillow
```

### 2. ONNX Models (Auto-Downloaded via `setup_models.py`)

Model weights (~1.6 GB for `all`, or ~980 MB for `fast`) are stored in `~/.cache/motion-face-swap/models` (override with `MOTION_FACE_SWAP_MODELS`).

| Model File | Role | Profile | Approx Size |
| --- | --- | --- | --- |
| `scrfd_2.5g.onnx` | Fast face detector + 5 landmarks | `required` | 3.2 MB |
| `arcface_w600k_r50.onnx` | 512-D face identity embedding | `required` | 166 MB |
| `inswapper_128.onnx` | Neural face swapper (+ auto-extracted `emap`) | `required` | 529 MB |
| `2dfan4.onnx` | 68-point facial landmark mesh | `fast`, `all` | 93 MB |
| `dfl_xseg.onnx` | Hand/hair/prop occlusion mask | `fast`, `all` | 67 MB |
| `bisenet_resnet_34.onnx` | Semantic face parser (19 classes) | `fast`, `all` | 89 MB |
| `gpen_bfr_256.onnx` | Fast 256×256 face enhancer | `fast`, `all` | 72 MB |
| `retinaface_10g.onnx` | High-recall detector for tiny faces | `all` | 16 MB |
| `gfpgan_1.4.onnx` | High-detail 512×512 face enhancer | `all` | 324 MB |

Download all models (recommended):

```bash
python3 scripts/setup_models.py --profile all
```

Or download only the fast profile (~980 MB):

```bash
python3 scripts/setup_models.py --profile fast
```

Verify installed models:

```bash
python3 scripts/setup_models.py --check
```

---

## Usage Commands

### 1. High-Quality Video Face Swap (`GFPGAN 512×512`)

```bash
python3 scripts/swap.py \
  --source /path/to/face.jpg \
  --target /path/to/reference_video.mp4 \
  --output /path/to/swapped_hq.mp4 \
  --enhancer gfpgan \
  --enhance-blend 0.80 \
  --color-match 0.70 \
  --occlusion
```

### 2. Fast Mobile / CPU Video Swap (`GPEN 256×256` @ `12 fps`)

```bash
python3 scripts/swap.py \
  --source /path/to/face.jpg \
  --target /path/to/reference_video.mp4 \
  --output /path/to/swapped_12fps.mp4 \
  --detector scrfd2.5g \
  --enhancer gpen256 \
  --max-fps 12 \
  --occlusion
```

### 3. Multi-Person / Crowd Video (Lock Onto One Target Person)

Pass a reference photo/frame of the specific person to replace so bystanders stay untouched:

```bash
python3 scripts/swap.py \
  --source /path/to/your_face.jpg \
  --target /path/to/reference_video.mp4 \
  --output /path/to/swapped_locked.mp4 \
  --enhancer gpen256 \
  --face-selector reference:/path/to/target_person_frame.png
```

Other `--face-selector` modes:
- `largest` (default): swaps the largest face in each frame
- `all`: swaps every detected face
- `index:N`: swaps the Nth face left-to-right

### 4. Image-to-Image Face Swap

```bash
python3 scripts/swap.py \
  --source /path/to/face.jpg \
  --target /path/to/target_photo.jpg \
  --output /path/to/swapped.png \
  --enhancer gfpgan
```

### 5. Live 1-Second Progress Monitor Dashboard

While `swap.py` is running, start the live web monitor in another terminal:

```bash
python3 scripts/live_monitor_server.py \
  --log /path/to/render.log \
  --status-file /path/to/swapped.status.json \
  --total-frames 157 \
  --port 18765
```

Then open `http://127.0.0.1:18765/` in your browser.

---

## Install as an AI Agent Skill

Clone this repository directly into your agent skills directory (e.g., `~/.gemini/config/skills/motion-face-swap` or `~/.claude/skills/motion-face-swap`):

```bash
git clone https://github.com/arpitkashyap2007-byte/MeshSwap-Video.git ~/.gemini/config/skills/motion-face-swap
python3 ~/.gemini/config/skills/motion-face-swap/scripts/setup_models.py --profile all
```

---

## Scope & Ethical Use

- This tool swaps **faces** onto existing video performers (preserving body, hair, clothing, camera motion, and audio); it is not a full-body diffusion video generator.
- Only use photos, videos, and likenesses that you own or are authorized to use.

**Credit:** `credit-Arpit09` · License: MIT
