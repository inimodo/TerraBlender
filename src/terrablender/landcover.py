"""Land cover of an orthophoto from FLAIR-HUB, the aerial segmentation model of the French mapping agency IGN.

The network (a Swin Transformer with a UPerNet decoder, trained on 20 cm aerial images) names the cover of every
pixel. The published weights belong to a decoder layout that current libraries no longer provide, so the small
decoder is written out here. PyTorch and timm are imported on first use.
"""

from __future__ import annotations

import importlib.util
import threading

import numpy as np

from . import models

MODEL_ID = "IGNF/FLAIR-HUB_LC-A_RGB_swinbase-upernet"
CLASSES = ("building", "greenhouse", "pool", "impervious", "pervious", "bare_soil", "water", "snow", "herbaceous",
           "agricultural", "plowed", "vineyard", "deciduous", "coniferous", "brushwood")
OUTPUTS = 19                                # the remaining outputs were not trained
GSD_M = 0.2                                 # pixel size of the training images
TILE_PX, OVERLAP_PX = 512, 160
MEAN, STD = (105.66, 111.35, 102.18), (52.23, 45.62, 44.30)


def build_network():
    import timm
    import torch
    from torch import nn
    from torch.nn import functional as F

    def convolution(inputs, outputs, kernel=1):
        return nn.Sequential(nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False), nn.BatchNorm2d(outputs), nn.ReLU())

    def resize(x, size):
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    class LandCover(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = timm.create_model("swin_base_patch4_window12_384", pretrained=False, features_only=True, img_size=TILE_PX)
            self.pools = nn.ModuleList(nn.Sequential(nn.AdaptiveAvgPool2d(size), convolution(1024, 256)) for size in (1, 2, 3, 6))
            self.context = convolution(2048, 256)
            self.skips = nn.ModuleList(convolution(width, 256) for width in (512, 256, 128))
            self.bottleneck = convolution(1280, 64, 3)
            self.head = nn.Conv2d(64, OUTPUTS, 1)

        def forward(self, image):
            height, width = image.shape[2:]
            features = [x.permute(0, 3, 1, 2).contiguous() for x in self.encoder(image)]
            deepest = features[-1]
            x = self.context(torch.cat([deepest] + [resize(pool(deepest), deepest.shape[2:]) for pool in self.pools], dim=1))
            pyramid = [x]
            for skip, feature in zip(self.skips, reversed(features[:-1])):
                x = resize(x, feature.shape[2:]) + skip(feature)
                pyramid.append(x)
            pyramid.append(resize(x, (height // 2, width // 2)))
            x = self.bottleneck(torch.cat([resize(level, (height // 4, width // 4)) for level in pyramid], dim=1))
            return F.interpolate(self.head(x), size=(height, width), mode="bilinear", align_corners=True)

    return LandCover()


def renamed(weights: dict) -> dict:
    """The published weights under this module's names. The "fusion" layers still hold their random start values,
    because training with one image source never used them, so they are left out."""
    result = {}
    for key, value in weights.items():
        encoder, decoder = key.partition("encoders.AERIAL_RGBI.seg_model.model."), key.partition("COSIA.seg_model.")
        if encoder[1]:
            result["encoder." + encoder[2]] = value
        elif decoder[1]:
            name = decoder[2]
            for old, new in (("decoder.psp.blocks.", "pools."), ("decoder.psp.out_conv.", "context."), ("decoder.fpn_stages.", "skips."),
                             (".skip_conv.", "."), ("decoder.fpn_bottleneck.", "bottleneck."), ("segmentation_head.0.", "head.")):
                name = name.replace(old, new)
            if not name.startswith("skips.4."):         # an unused stage of the training code
                result[name] = value
    return result


def ready(device: str = "auto") -> tuple[bool, str]:
    """Whether the land-cover model can run, without importing PyTorch."""
    missing = [name for name in ("torch", "timm", "safetensors", "huggingface_hub") if importlib.util.find_spec(name) is None]
    return (False, f"{', '.join(missing)} not installed. Run start.bat to complete the setup.") if missing else (True, "")


class LandCoverModel:
    def __init__(self, device: str, progress=lambda message: None):
        import torch
        from safetensors.torch import load_file

        self.torch, self.device, self.lock = torch, device, threading.Lock()
        weights = next(models.fetch(MODEL_ID, progress).glob("*.safetensors"))
        self.network = build_network()
        self.network.load_state_dict(renamed(load_file(str(weights))), strict=True)
        self.network.to(device).eval()

    def close(self) -> None:
        """Free the device memory for the next model."""
        self.network = None
        if self.device != "cpu":
            self.torch.cuda.empty_cache()

    def probabilities(self, rgb: np.ndarray, check_cancel=lambda: None, progress=lambda message: None) -> np.ndarray:
        """Class probabilities (classes, rows, columns) of an image, as 16-bit floats.

        Needs about 80 bytes per pixel; the caller passes large areas in blocks."""
        torch = self.torch
        rows, columns = rgb.shape[:2]
        step = TILE_PX - OVERLAP_PX
        pad = OVERLAP_PX // 2
        bottom, right = (-(rows + 2 * pad - TILE_PX) % step, -(columns + 2 * pad - TILE_PX) % step)
        padded = np.pad(rgb, ((pad, pad + bottom), (pad, pad + right), (0, 0)), mode="symmetric" if min(rows, columns) > 2 * pad + step
                        else "edge")
        ramp = np.clip((np.arange(TILE_PX) + 0.5) / OVERLAP_PX, 0, 1)
        ramp = np.minimum(ramp, ramp[::-1])
        window = np.outer(ramp, ramp).astype(np.float32)
        total = np.zeros((len(CLASSES), *padded.shape[:2]), np.float32)
        weight = np.zeros(padded.shape[:2], np.float32)
        starts = [(y, x) for y in range(0, padded.shape[0] - TILE_PX + 1, step) for x in range(0, padded.shape[1] - TILE_PX + 1, step)]
        batch = 8 if self.device != "cpu" else 2
        mean, std = (torch.tensor(v, device=self.device).view(1, 3, 1, 1) for v in (MEAN, STD))
        first = 0
        while first < len(starts):
            check_cancel()
            progress(f"Recognising the ground in the orthophoto · {min(first + batch, len(starts))} of {len(starts)} tiles")
            group = starts[first:first + batch]
            pixels = np.stack([padded[y:y + TILE_PX, x:x + TILE_PX, :3] for y, x in group])
            try:
                with self.lock, torch.inference_mode():
                    image = (torch.from_numpy(pixels).to(self.device).permute(0, 3, 1, 2).float() - mean) / std
                    with torch.autocast("cuda", dtype=torch.float16, enabled=self.device != "cpu"):
                        scores = self.network(image)
                    shares = scores[:, :len(CLASSES)].float().softmax(1).cpu().numpy()
            except torch.OutOfMemoryError:
                if batch == 1:
                    raise
                image = scores = None
                torch.cuda.empty_cache()
                batch //= 2             # another program uses the graphics card: continue with fewer tiles at a time
                continue
            for (y, x), share in zip(group, shares):
                total[:, y:y + TILE_PX, x:x + TILE_PX] += share * window
                weight[y:y + TILE_PX, x:x + TILE_PX] += window
            first += len(group)
        total /= np.maximum(weight, 1e-6)
        return total[:, pad:pad + rows, pad:pad + columns].astype(np.float16)
