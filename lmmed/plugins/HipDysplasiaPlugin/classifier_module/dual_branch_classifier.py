from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class JointBranchEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.features(inputs)

    def forward_embedding(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.pool(self.forward_features(inputs))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward_embedding(inputs)


class DualBranchHipClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.left_branch = JointBranchEncoder()
        self.right_branch = JointBranchEncoder()
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(128 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def encode(self, left_inputs: torch.Tensor, right_inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        left_embedding = self.left_branch(left_inputs)
        right_embedding = self.right_branch(right_inputs)
        return left_embedding, right_embedding

    def forward_from_feature_maps(
        self,
        left_features: torch.Tensor,
        right_features: torch.Tensor,
    ) -> torch.Tensor:
        left_embedding = self.left_branch.pool(left_features)
        right_embedding = self.right_branch.pool(right_features)
        combined = torch.cat(
            [left_embedding, right_embedding, torch.abs(left_embedding - right_embedding)],
            dim=1,
        )
        return self.classifier(combined).squeeze(1)

    def forward_with_feature_maps(
        self,
        left_inputs: torch.Tensor,
        right_inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        left_features = self.left_branch.forward_features(left_inputs)
        right_features = self.right_branch.forward_features(right_inputs)
        logits = self.forward_from_feature_maps(left_features, right_features)
        return logits, left_features, right_features

    def forward(self, left_inputs: torch.Tensor, right_inputs: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_feature_maps(left_inputs, right_inputs)
        return logits

    def load_from_single_branch_checkpoint(self, checkpoint_path: Path) -> bool:
        if not checkpoint_path.exists():
            return False
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        feature_weights = {
            key.replace("features.", "", 1): value
            for key, value in state_dict.items()
            if key.startswith("features.")
        }
        if not feature_weights:
            return False
        self.left_branch.features.load_state_dict(feature_weights, strict=False)
        self.right_branch.features.load_state_dict(feature_weights, strict=False)
        return True
