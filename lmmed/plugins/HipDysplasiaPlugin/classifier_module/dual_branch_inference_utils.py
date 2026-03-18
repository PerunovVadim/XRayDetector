from __future__ import annotations

from typing import Iterable

import torch

try:
    from .image_utils import canonicalize_joint_patch, image_to_tensor, prepare_joint_patch_info
except ImportError:
    from image_utils import canonicalize_joint_patch, image_to_tensor, prepare_joint_patch_info


def build_dual_branch_tensors(
    image,
    left_box: tuple[int, int, int, int],
    right_box: tuple[int, int, int, int],
    image_size: int,
    *,
    crop_mode: str,
    margin_x_ratio: float,
    margin_y_ratio: float,
    crop_translate_offset: tuple[float, float] | None = None,
    joint_center_window_ratio: float = 0.55,
) -> tuple[torch.Tensor, torch.Tensor]:
    left_offset = crop_translate_offset
    right_offset = None
    if crop_translate_offset is not None:
        right_offset = (-float(crop_translate_offset[0]), float(crop_translate_offset[1]))

    left_patch, _ = prepare_joint_patch_info(
        image,
        left_box,
        image_size,
        margin_x_ratio=margin_x_ratio,
        margin_y_ratio=margin_y_ratio,
        crop_mode=crop_mode,
        crop_translate_offset=left_offset,
        joint_center_window_ratio=joint_center_window_ratio,
    )
    right_patch, _ = prepare_joint_patch_info(
        image,
        right_box,
        image_size,
        margin_x_ratio=margin_x_ratio,
        margin_y_ratio=margin_y_ratio,
        crop_mode=crop_mode,
        crop_translate_offset=right_offset,
        joint_center_window_ratio=joint_center_window_ratio,
    )
    right_patch = canonicalize_joint_patch(right_patch, "right")
    left_tensor = torch.from_numpy(image_to_tensor(left_patch))
    right_tensor = torch.from_numpy(image_to_tensor(right_patch))
    return left_tensor, right_tensor


def predict_probability_with_offsets(
    model,
    image,
    left_box: tuple[int, int, int, int],
    right_box: tuple[int, int, int, int],
    image_size: int,
    *,
    crop_mode: str,
    device: torch.device,
    offsets: Iterable[tuple[float, float]],
    margin_x_ratio: float = 0.12,
    margin_y_ratio: float = 0.12,
    joint_center_window_ratio: float = 0.55,
) -> float:
    left_tensors: list[torch.Tensor] = []
    right_tensors: list[torch.Tensor] = []
    for offset in offsets:
        left_tensor, right_tensor = build_dual_branch_tensors(
            image,
            left_box,
            right_box,
            image_size,
            crop_mode=crop_mode,
            margin_x_ratio=margin_x_ratio,
            margin_y_ratio=margin_y_ratio,
            crop_translate_offset=offset,
            joint_center_window_ratio=joint_center_window_ratio,
        )
        left_tensors.append(left_tensor)
        right_tensors.append(right_tensor)

    left_batch = torch.stack(left_tensors, dim=0).to(device)
    right_batch = torch.stack(right_tensors, dim=0).to(device)

    with torch.no_grad():
        probs = torch.sigmoid(model(left_batch, right_batch))
    return float(probs.mean().item())
