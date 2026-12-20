# Openjutsu Full Diffusion Bridge (Optional Cloud GPU)

> **Credit:** `credit-Arpit09`

`MeshSwap-Video` runs **100% locally on CPU** (no GPU needed) for:
- Simple Motion Transfer (`scripts/swap.py`)
- Advanced Multi-Person Discovery (`scripts/openjutsu_suite.py find-people`)
- Targeted Close-Up `Fix Faces` (`scripts/openjutsu_suite.py fix-faces`)
- `Fix Colours` & Relight Tone Grading (`scripts/openjutsu_suite.py fix-colors`)
- Full Source & Video QA Breakdown (`scripts/breakdown_qa.py`)

## When you need FULL Generative Diffusion (`D3voz/openjutsu`)
CPU-only VPSes (e.g., 4 vCPU, 8 GB RAM, 20 GB disk) **cannot** run `MiniMax H3`, `SAM 3.1`, `Qwen3-VL 8B`, or `FLUX` locally (those need **16 GB+ NVIDIA VRAM, 64 GB RAM, and ~40–60+ GB disk**).

To run full `D3voz/openjutsu` (full-body clothes/hair/object/background swap):
1. Rent or spin up an **NVIDIA GPU backend** (e.g., RunPod RTX 4090 / A40, Vast.ai, or Comfy Developer Platform) running **ComfyUI 0.41.2+** with Openjutsu's custom nodes and models.
2. Host Openjutsu's lightweight Next.js frontend on your VPS (with `OPENJUTSU_PASSWORD` ≥ 12 chars over HTTPS) and set:
   ```bash
   COMFY_BASE_URL=https://your-gpu-comfy-endpoint
   COMFY_API_KEY=your-workspace-api-key
   ```
3. Stop the GPU pod whenever you're done rendering so you only pay per active minute.

## Free GPU Note
- **Kaggle Free GPU** (`2× Tesla T4`, ~30 hrs/week, no credit card): great for **20–30× faster GPU `MeshSwap-Video`** or FaceFusion, though `30 GB` RAM is tight for full `MiniMax H3`.
- **Modal Free Starter Credits**: serverless `L4 / A10G / A100` (requires card verification) can run full diffusion workflows pay-per-second.
