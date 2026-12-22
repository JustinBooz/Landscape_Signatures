"""Scale-to-zero Modal encoders for Landscape Index uploads.

Only frozen image encoders run here. The website keeps its queue, cache, scoring,
and national model on the analysis service. Both GPU pools have one container.
"""
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL_ROOT = (HERE.parents[2] if len(HERE.parents) > 2 and
              (HERE.parents[2] / "tools/dinov3/dinov3").is_dir() else None)
VOLUME = modal.Volume.from_name("landscape-index-encoders")
IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.8.0", "torchvision==0.23.0", "safetensors==0.5.3",
        "numpy==1.26.4", "Pillow==11.1.0",
    )
)
if LOCAL_ROOT is not None:  # image build on the checkout; remote module import uses the already built image
    IMAGE = (IMAGE
             .add_local_dir(str(LOCAL_ROOT / "tools/dinov3/dinov3"), "/opt/landscape/tools/dinov3/dinov3")
             .add_local_file(str(HERE / "vendor/national_quant.py"), "/opt/landscape/quant/national_quant.py")
             .add_local_file(str(HERE / "vendor/native7b_query.py"), "/opt/landscape/quant/native7b_query.py"))
app = modal.App("landscape-index-upload-encoders", image=IMAGE)

EXPECTED_INT8 = "497ecb1160378991653c6c23d46762f5ecc807b453cbc13d9bc1e204ea95eb4e"
INT8_CONTRACT = "dinov3-vit7b16-518-int8wo-cls-l2-v1"
VITL_BACKBONE_SHA = "8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035"
VITL_HEAD_SHA = "cadc08bf2fd664baf3e440377c95825c764d44b9c7cef58b7944e95ca6b7b5ab"
MAX_IMAGE_BYTES = 24 * 2**20


def _verified_file(path: str, expected: str) -> None:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Model volume artifact differs: {Path(path).name}")


def _code_hashes() -> dict:
    import hashlib

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    dino = Path("/opt/landscape/tools/dinov3/dinov3")
    h = hashlib.sha256()
    for path in sorted(dino.rglob("*.py")):
        h.update(str(path.relative_to(dino)).encode() + b"\0")
        h.update(path.read_bytes())
    return {"worker_sha256": digest(__file__),
            "quant_loader_sha256": digest("/opt/landscape/quant/national_quant.py"),
            "native_query_sha256": digest("/opt/landscape/quant/native7b_query.py"),
            "dino_tree_sha256": h.hexdigest()}


@app.cls(
    gpu="L4", cpu=2, memory=12288, volumes={"/models": VOLUME},
    min_containers=0, max_containers=1, buffer_containers=0,
    scaledown_window=15, timeout=120,
)
class Native7B:
    @modal.enter()
    def load(self):
        import sys
        sys.path.insert(0, "/opt/landscape/quant")
        import national_quant as Q
        import native7b_query as N7

        N7.REPO = Path("/opt/landscape")
        artifact = Path("/models/dinov3_vit7b16_int8")
        self.model, self.load_info = Q.load_quantized(artifact, device="cuda", threads=2, mode="dequant")
        if self.load_info["artifact_sha256"] != EXPECTED_INT8 or self.load_info["contract"] != INT8_CONTRACT:
            raise ValueError("Unexpected INT8 encoder identity")
        self.query = N7
        self.code_hashes = _code_hashes()

        import torch
        from dinov3.hub.backbones import dinov3_vitl16
        from dinov3.eval.text.vision_tower import build_vision_model

        _verified_file("/models/vitl_backbone.pth", VITL_BACKBONE_SHA)
        _verified_file("/models/vitl_visual_head.pt", VITL_HEAD_SHA)
        backbone = dinov3_vitl16(pretrained=False)
        backbone.load_state_dict(torch.load("/models/vitl_backbone.pth", map_location="cpu", mmap=True,
                                            weights_only=True), strict=True, assign=True)
        vision = build_vision_model(2048, None, True, 2, .3, True, True, 1,
                                    "mean", False, backbone=backbone)
        vision.head.load_state_dict(torch.load("/models/vitl_visual_head.pt", map_location="cpu",
                                               mmap=True, weights_only=True), strict=True, assign=True)
        self.vision = vision.eval().requires_grad_(False).to("cuda")

    @modal.method()
    def encode(self, blob: bytes) -> dict:
        import hashlib
        import numpy as np

        if not blob or len(blob) > MAX_IMAGE_BYTES:
            raise ValueError("Image exceeds upload bound")
        vector, timing = self.query.encode(self.model, blob)
        if vector.shape != (4096,) or not np.isfinite(vector).all() or abs(float(np.linalg.norm(vector)) - 1) > 1e-5:
            raise ValueError("Invalid native descriptor")
        return {
            "schema": "modal-native7b-int8-v1", "vector": vector.tolist(),
            "input_sha256": hashlib.sha256(blob).hexdigest(),
            "contract": INT8_CONTRACT, "artifact_sha256": EXPECTED_INT8,
            "forward_s": timing["forward_s"], "device": "cuda", "code_hashes": self.code_hashes,
        }

    @modal.method()
    def encode_vitl(self, crop_chw: bytes) -> dict:
        import hashlib
        import numpy as np
        import torch
        import torch.nn.functional as F

        if len(crop_chw) != 3 * 518 * 518:
            raise ValueError("Invalid canonical crop dimensions")
        chw = np.frombuffer(crop_chw, np.uint8).copy().reshape(1, 3, 518, 518)
        x = torch.from_numpy(chw).to(device="cuda", dtype=torch.float32) / 255.
        mean = torch.tensor([.485, .456, .406], device="cuda").reshape(1, 3, 1, 1)
        std = torch.tensor([.229, .224, .225], device="cuda").reshape(1, 3, 1, 1)
        x = F.interpolate((x - mean) / std, size=(528, 528), mode="bicubic", align_corners=False)
        with torch.inference_mode():
            cls, patches, reg = self.vision.get_backbone_features(x)
            aligned = self.vision.head(torch.cat([cls.unsqueeze(1), reg, patches], dim=1))
            aligned = aligned[:, int(self.vision.num_register_tokens) + 1:]
        if tuple(aligned.shape) != (1, 1089, 1024):
            raise ValueError("Unexpected ViT-L lattice")
        aligned = aligned[0].float().cpu().numpy()
        cls = cls[0].float().cpu().numpy()
        return {
            "schema": "modal-vitl-dinotxt-v1", "aligned": aligned.tobytes(),
            "aligned_shape": [1089, 1024], "cls": cls.tobytes(), "cls_shape": [1024],
            "dtype": "float32", "crop_sha256": hashlib.sha256(crop_chw).hexdigest(),
            "backbone_sha256": VITL_BACKBONE_SHA, "head_sha256": VITL_HEAD_SHA,
            "code_hashes": self.code_hashes,
        }
