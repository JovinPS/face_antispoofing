import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import numpy as np
import cv2
from insightface.utils import face_align

from CDCNs import CDCN  # or CDCNpp if using that


class LiveSpoofPredictor:
    def __init__(
        self,
        detector,
        checkpoint_path: str,
        model_ctor=None,
        img_size: int = 256,
        depth_size: int = 32,
        device: str = None,
    ):
        """
        model_ctor: lambda that returns your model instance
                    e.g. lambda: CDCNpp(basic_conv=Conv2d_cd, theta=0.7)

        insight_root: where antelopev2 model is stored
        """

        # Device
        self.device = torch.device(device) if device else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.depth_size = depth_size

        # ------------------------------------------
        # Init InsightFace Face Detector + Alignment
        # ------------------------------------------
        self.detector = detector

        # ------------------------------------------
        # Load CDCN Model
        # ------------------------------------------
        self.model = (model_ctor() if model_ctor else CDCN()).to(self.device)

        state = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state, strict=False)
        self.model.eval()

        # ------------------------------------------
        # Preprocessing (same as training)
        # ------------------------------------------
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize([0.5]*3, [0.5]*3)
        ])


    # ----------------------------------------------
    # Helper: compute bbox area
    # ----------------------------------------------
    def _bbox_area(self, b):
        x1, y1, x2, y2, _ = b
        return max(0, x2 - x1) * max(0, y2 - y1)

    # ----------------------------------------------
    # Face Detection + Alignment
    # ----------------------------------------------
    def _detect_and_align(self, img):
        if img is None:
            print("No image found")
            return {"Status": "No image found"}

        rotated_img = None
        bboxes = None
        landmarks = None
        used_angle = None

        for angle in [0, 90, 180, 270]:
            if angle == 0:
                rotated = img
            elif angle == 90:
                rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif angle == 180:
                rotated = cv2.rotate(img, cv2.ROTATE_180)
            elif angle == 270:
                rotated = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

            bboxes, landmarks = self.detector.detect(rotated)

            if bboxes is not None and len(bboxes) > 0:
                rotated_img = rotated
                used_angle = angle
                # print("used_angle:", used_angle)
                break

        if bboxes is None or len(bboxes) == 0:
            print("No face detected")
            return {"Status": "No face detected"}

        # Pick the largest face
        best_idx = int(np.argmax([self._bbox_area(b) for b in bboxes]))
        best_bbox = bboxes[best_idx]
        # Expand bounding box and crop (no alignment)
        h, w = img.shape[:2]
        x1, y1, x2, y2 = best_bbox[:4]

        bw = x2 - x1
        bh = y2 - y1

        # Different expansion ratios
        expand_lr = 0.10   # left & right
        expand_top = 0.10
        expand_bottom = 0.05

        ex1 = max(0, int(x1 - expand_lr * bw))
        ey1 = max(0, int(y1 - expand_top * bh))
        ex2 = min(w, int(x2 + expand_lr * bw))
        ey2 = min(h, int(y2 + expand_bottom * bh))

        cropped = rotated_img[ey1:ey2, ex1:ex2]

        # Resize for CDCN
        cropped = cv2.resize(cropped, (256, 256))
        pil_img = Image.fromarray(cropped)

        return {
            "Status": "detected",
            "angle": used_angle,
            "aligned_image": pil_img,
            "aligned_embed": cropped
        }


    # ----------------------------------------------
    # Forward the aligned face through CDCN
    # ----------------------------------------------
    @torch.no_grad()
    def _forward_map(self, img_tensor: torch.Tensor):
        out = self.model(img_tensor.to(self.device))

        # unpack map_x
        if isinstance(out, (tuple, list)):
            map_x = out[0]
        else:
            map_x = out

        # normalize shape to [B,H,W]
        if map_x.ndim == 4 and map_x.size(1) == 1:
            map_x = map_x[:, 0]
        elif map_x.ndim == 4 and map_x.size(1) > 1:
            map_x = map_x.mean(dim=1)

        # resize to 32x32 if needed
        if map_x.shape[-2:] != (self.depth_size, self.depth_size):
            map_x = F.interpolate(
                map_x.unsqueeze(1),
                size=(self.depth_size, self.depth_size),
                mode="bilinear",
                align_corners=False
            ).squeeze(1)

        return map_x.cpu()


    # ----------------------------------------------
    # Public Predict API
    # ----------------------------------------------
    @torch.no_grad()
    def predict(self, image, threshold: float = None, return_map: bool = False):
        # 1. FACE DETECTION + ALIGNMENT
        result = self._detect_and_align(image)
        if(result["Status"]!="detected"):
            return {"Status":result["Status"]}
        else:
            aligned_pil=result["aligned_image"]
            aligned_embed=result["aligned_embed"]
            if aligned_pil is None:
                print("No faces found in image.")
                return {"Status": "No face detected"}

            # 2. APPLY TRAINING PREPROCESSING
            x = self.transform(aligned_pil).unsqueeze(0)  # [1,3,256,256]

            # 3. FORWARD THROUGH CDCN
            depth_map = self._forward_map(x)  # [1,32,32]

            # 4. SCORE
            score = float(depth_map.mean().item())
            # print("Liveness score:", score)

            # 5. DECISION
            label = None
            if threshold is not None:
                label = "LIVE" if score >= threshold else "SPOOF"
            print(f"{label} image")

            out = {"score": score, "label": label}
            if return_map:
                out["depth_map"] = depth_map
            return {"Status":"success", "prediction":out, "aligned_embed":aligned_embed}
