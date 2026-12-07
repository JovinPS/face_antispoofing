# Face Anti-Spoofing with Central Difference Convolutional Networks (CDCN)

A depth-supervised face presentation attack detection (PAD) system that classifies a face image as **live** or **spoof** (printed photo, screen replay, etc.). It is built on the CDCN architecture from *Searching Central Difference Convolutional Networks for Face Anti-Spoofing* (Yu et al., CVPR 2020) and was developed for customer-verification workflows.

> **Result:** ACER of **~6%** after pre-training on public benchmarks and fine-tuning on a domain-specific dataset. See [Results](#results) for the evaluation protocol.

---

## Table of Contents

1. [Overview](#overview)
2. [How It Works](#how-it-works)
3. [Repository Structure](#repository-structure)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Training Details](#training-details)
7. [Threshold Selection](#threshold-selection)
8. [Results](#results)
9. [Limitations](#limitations)
10. [Acknowledgements and References](#acknowledgements-and-references)

---

## Overview

Face recognition systems can be fooled by presentation attacks: a printed photo, a phone or monitor replaying a video, or a mask. This project adds a **passive, single-image liveness check** in front of the recognition step. No user interaction (blink, head turn) is required.

Key features:

- **Depth-supervised CDCN** that learns fine-grained texture and gradient cues which distinguish real skin from print or screen artifacts.
- **Single-frame inference**: one RGB image in, a liveness score and a LIVE/SPOOF label out.
- **Robust preprocessing**: face detection with automatic handling of rotated images (0/90/180/270 degrees), largest-face selection, margin-expanded cropping.
- **Batch pipeline** for scoring stored customer images and logging results with retry handling.

## How It Works

### 1. Central Difference Convolution (CDC)

Vanilla convolutions capture intensity-level information, which is easily affected by lighting and camera differences. CDC combines the standard convolution with a *central difference* term that captures local gradient (detail) information:

```
y(p0) = θ · Σ w(pn) · (x(p0 + pn) − x(p0))   +   (1 − θ) · Σ w(pn) · x(p0 + pn)
          \_______ central difference _______/      \______ vanilla convolution ______/
```

`θ ∈ [0, 1]` balances the two terms. CDC is effective at exposing the subtle texture differences between genuine faces and spoof media. The architecture in `CDCNs.py` stacks CDC layers in a multi-level backbone whose features are fused and regressed into a single-channel depth map.

### 2. Depth supervision

Instead of a binary classification loss, the network regresses a **32×32 pseudo-depth map**:

| Class | Target depth map |
|-------|------------------|
| Live  | 2D Gaussian "dome" (high in the face centre, falling off toward the edges), approximating the 3D structure of a face |
| Spoof | All zeros (flat surface, no facial depth) |

This pixel-wise supervision gives the model a richer training signal than a single label and discourages it from memorising dataset-specific shortcuts. Note that the original paper uses PRNet-generated depth maps for live faces; this project uses a synthetic Gaussian approximation instead, which avoids a dense-alignment dependency.

### 3. Inference

```
Image → face detection → largest face → expanded crop → resize 256×256
      → normalise → CDCN → 32×32 depth map → mean(depth) = liveness score
      → score ≥ threshold ? LIVE : SPOOF
```

The **mean of the predicted depth map** is the liveness score. Live faces produce a map resembling the dome (high mean); spoofs produce a map near zero (low mean).

## Repository Structure

| File | Description |
|------|-------------|
| `CDCNs.py` | Model definitions: central difference convolution layer (`Conv2d_cd`) and the CDCN / CDCN++ architectures. Adapted from the official implementation by Zitong Yu. |
| `cdcn_predict.py` | Inference module. `LiveSpoofPredictor` wraps face detection, cropping, preprocessing, model loading and scoring behind a single `predict()` call. |
| `pipeline.py` | Batch inference job. Fetches stored customer images from a database, decodes them, runs liveness detection, and writes results to an audit/log table, with batched inserts and automatic retries. |

## Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install torch torchvision opencv-python pillow numpy insightface onnxruntime scikit-learn
# Only needed for pipeline.py:
pip install cx_Oracle requests
```

Requirements: Python 3.8+, PyTorch. A GPU is optional; inference runs on CPU.

> **Model weights:** The fine-tuned checkpoint was trained on proprietary data and is **not** included in this repository. To reproduce, train your own using the official training script and the public datasets listed below.

## Usage

### Single image

```python
import cv2
from insightface.app import FaceAnalysis
from cdcn_predict import LiveSpoofPredictor

# Face detector (InsightFace, antelopev2 model pack)
app = FaceAnalysis(name="antelopev2", root="<path-to-models>", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_thresh=0.3, det_size=(224, 224))
detector = app.models["detection"]

predictor = LiveSpoofPredictor(detector, checkpoint_path="path/to/checkpoint.pth")

img = cv2.imread("test.jpg")                       # BGR image
result = predictor.predict(img, threshold=0.11, return_map=True)

print(result["Status"])                            # "success" | "No face detected" | "No image found"
print(result["prediction"]["score"])               # mean depth (liveness score)
print(result["prediction"]["label"])               # "LIVE" or "SPOOF"
```

**Return values of `predict()`**

| Key | Meaning |
|-----|---------|
| `Status` | `success`, `No face detected`, or `No image found` |
| `prediction.score` | Mean of the predicted depth map |
| `prediction.label` | `LIVE` / `SPOOF` (only if `threshold` is given) |
| `prediction.depth_map` | 1×32×32 tensor (only if `return_map=True`) |
| `aligned_embed` | The cropped face as a NumPy array |

### Batch pipeline

`pipeline.py` is a scheduled job: it selects the previous day's verified customer images, scores each one, and inserts the outcome (`Success`, `Image not live`, `No face detected`, ...) into a log table for manual review. It processes rows in batches, commits per batch, and retries the whole job up to 6 times on database errors. Configure database credentials, model paths and the threshold through environment variables or a config file, never in source.

## Training Details

- **Architecture:** CDCN (optionally CDCN++), `θ = 0.7`
- **Input:** 256×256 RGB face crops, normalised to `[-1, 1]`
- **Target:** 32×32 depth map (Gaussian dome for live, zeros for spoof)
- **Loss:** depth regression (MSE) with contrastive depth loss, as in the official training script
- **Stage 1, pre-training:** public benchmarks CASIA-FASD, OULU-NPU and SiW
- **Stage 2, fine-tuning:** a domain-specific dataset collected from the target deployment environment (real capture conditions, devices and attack types) to close the domain gap
- **Face preprocessing:** the same detector and crop-margin settings are used for training and inference, so the model never sees a distribution shift between the two

## Threshold Selection

The classifier outputs a continuous score, and the decision threshold sets the trade-off between the two error types:

- **APCER**: attacks accepted as live (security risk)
- **BPCER**: genuine users rejected as spoof (user friction)
- **ACER** = (APCER + BPCER) / 2

The threshold is chosen on a held-out **validation** set (never the test set) by sweeping the score and inspecting the ROC/DET curve, then fixed before final evaluation.

## Results

| Setting | APCER | BPCER | ACER |
|---------|-------|-------|------|
| Fine-tuned model on domain-specific test set | **6.19%** | **7.06%** | **6.62%** |

Fine-tuning data: 1,027 training images (583 live, 444 spoof) and 372 validation images (271 live, 101 spoof). Spoof samples cover printed photos, screen replays, cut and paste images. Metrics are reported on the validation set, which was also used for checkpoint and threshold selection, so results are in-domain and may be slightly optimistic.

## Limitations

- **Single-frame, RGB only.** No temporal cues, infrared or true depth sensing, so high-quality 3D masks and advanced digital attacks (deepfakes, injection attacks) may bypass it.
- **Domain sensitivity.** Performance depends on camera, lighting and attack types similar to the training data; re-validate and re-tune the threshold when the capture setup changes.
- **Synthetic depth targets.** The Gaussian dome is a coarse approximation of face geometry.
- **Detection dependency.** A face that is not detected is not scored.
- **Fairness.** Evaluate across skin tones, ages and genders before deployment.

## Acknowledgements and References

- Z. Yu, C. Zhao, Z. Wang, Y. Qin, Z. Su, X. Li, F. Zhou, G. Zhao. **Searching Central Difference Convolutional Networks for Face Anti-Spoofing.** CVPR 2020. [arXiv:2003.04092](https://arxiv.org/abs/2003.04092)
- Official implementation by Zitong Yu: [github](https://github.com/ZitongYu/CDCN), from which `CDCNs.py` and the training procedure are adapted.
- Z. Yu et al. *Multi-Modal Face Anti-Spoofing Based on Central Difference Networks.* CVPRW 2020.
- Datasets: CASIA-FASD, OULU-NPU, SiW.
- Face detection: [InsightFace](https://github.com/deepinsight/insightface).
