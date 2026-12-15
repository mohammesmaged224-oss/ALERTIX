"""Dashcam collision classifier: probability that a single frame shows a collision.

Scope: static image classification only (Collision vs No_Collision). It does not detect objects,
track vehicles, or recognise driving behavior (that comes from vehicle measurements, see modules/driving_behavior). Temporal confirmation across frames is done by the
fusion layer (see fusion/crash_confirmation.py).

Checkpoint contract (written by the CV training notebook with torch.save):
    state_dict (or model_state_dict) : weights
    arch (or architecture)           : torchvision name, e.g. "efficientnet_b0", "resnet18", "mobilenet_v2"
    img_size, mean, std              : preprocessing used in training (defaults: 224 and ImageNet statistics)
    threshold                        : frame-level decision threshold chosen on validation data (informational)
PyTorch is imported lazily, so the rest of the project works without it.
"""

from __future__ import annotations

from pathlib import Path
from ...data_contracts import DashcamAnalysis, InputSource

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
COLLISION_CLASS_INDEX = 1


def _build_two_class_network(architecture: str):
    import torch.nn as nn
    from torchvision import models

    network = getattr(models, architecture)(weights=None)
    if architecture.startswith("resnet"):
        network.fc = nn.Linear(network.fc.in_features, 2)
    elif architecture.startswith("efficientnet"):
        network.classifier[1] = nn.Linear(network.classifier[1].in_features, 2)
    elif architecture.startswith("mobilenet_v3"):
        network.classifier[3] = nn.Linear(network.classifier[3].in_features, 2)
    elif architecture.startswith("mobilenet_v2"):
        network.classifier[1] = nn.Linear(network.classifier[1].in_features, 2)
    elif architecture.startswith("convnext"):
        network.classifier[2] = nn.Linear(network.classifier[2].in_features, 2)
    else:
        raise ValueError(f"Unsupported architecture in checkpoint: {architecture}")
    return network


class DashcamCollisionClassifier:
    source = InputSource.TRAINED_MODEL

    def __init__(self, checkpoint_path: Path, device: str = "cpu") -> None:
        import torch
        from torchvision import transforms

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        weights = checkpoint.get("state_dict") or checkpoint.get("model_state_dict")
        architecture = checkpoint.get("arch") or checkpoint.get("architecture")
        if weights is None or architecture is None:
            raise ValueError("Checkpoint must contain the weights ('state_dict') and the architecture ('arch')")
        self._torch = torch
        self._device = torch.device(device)
        self.architecture: str = architecture
        self.model_name = f"{architecture}_collision_classifier"
        self.reference_threshold: float = float(checkpoint.get("threshold", 0.5))
        image_size = int(checkpoint.get("img_size", 224))
        mean = tuple(checkpoint.get("mean", IMAGENET_MEAN))
        std = tuple(checkpoint.get("std", IMAGENET_STD))

        self._network = _build_two_class_network(architecture)
        self._network.load_state_dict(weights)
        self._network.to(self._device).eval()
        self._preprocess = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "DashcamCollisionClassifier":
        return cls(path, device)

    def collision_probability(self, image, use_flip_averaging: bool = True) -> float:
        """image: a PIL.Image. The probability is averaged with the horizontally flipped frame."""
        torch = self._torch
        batch = self._preprocess(image.convert("RGB")).unsqueeze(0).to(self._device)
        with torch.no_grad():
            probability = torch.softmax(self._network(batch), dim=1)[0, COLLISION_CLASS_INDEX]
            if use_flip_averaging:
                flipped = torch.softmax(self._network(torch.flip(batch, dims=[3])), dim=1)[0, COLLISION_CLASS_INDEX]
                probability = (probability + flipped) / 2
        return float(probability)

    def analyze(self, image) -> DashcamAnalysis:
        return DashcamAnalysis(collision_probability=self.collision_probability(image), source=InputSource.TRAINED_MODEL)
