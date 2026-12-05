"""EfficientNet-B3 (ImageNet) backbone that outputs a 1536-d pooled feature vector."""
from pathlib import Path

import torch
from torchvision.models import efficientnet_b3

HERE = Path(__file__).parent
IMG_SIZE = 300
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_backbone() -> torch.nn.Module:
    m = efficientnet_b3()
    state = torch.load(HERE / "models" / "efficientnet_b3.pth", map_location="cpu", weights_only=True)
    m.load_state_dict(state)
    m.classifier = torch.nn.Identity()  # keep pooled 1536-d features
    return m.eval()
