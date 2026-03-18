from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
except Exception:  # pragma: no cover - необязательная зависимость
    pydicom = None  # type: ignore[assignment]
    apply_voi_lut = None  # type: ignore[assignment]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

HIP_JOINT_HEURISTIC_PROFILES: dict[str, dict[str, object]] = {
    "default": {
        "roi_ratios": (0.12, 0.18, 0.88, 0.95),
        "left_ratios": (0.11, 0.16, 0.47, 0.65),
        "right_ratios": (0.53, 0.16, 0.92, 0.65),
        "boxes_relative_to_roi": True,
    },
    "high_hip_prior": {
        "roi_ratios": (0.0, 0.0, 1.0, 1.0),
        "left_ratios": (0.10, 0.02, 0.44, 0.40),
        "right_ratios": (0.56, 0.02, 0.90, 0.40),
        "boxes_relative_to_roi": True,
    },
}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def is_dicom_file(path: Path) -> bool:
    return not is_image_file(path)


def normalize_array_to_uint8(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    if array.ndim > 2:
        array = np.squeeze(array)
    if array.ndim > 2:
        array = array[0]

    low = float(np.percentile(array, 1.0))
    high = float(np.percentile(array, 99.0))
    if high <= low:
        low = float(array.min())
        high = float(array.max())
    if high <= low:
        return np.zeros_like(array, dtype=np.uint8)

    array = np.clip(array, low, high)
    array = (array - low) / (high - low)
    return (array * 255.0).astype(np.uint8)


def load_dicom_array(path: Path) -> np.ndarray:
    if pydicom is None or apply_voi_lut is None:
        raise RuntimeError("Для чтения DICOM-файлов классификатору требуется pydicom")
    dataset = pydicom.dcmread(str(path), force=True)
    array = apply_voi_lut(dataset.pixel_array, dataset)
    if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
        array = np.max(array) - array
    return normalize_array_to_uint8(array)


def load_grayscale_image(path: Path) -> Image.Image:
    if is_image_file(path):
        image = Image.open(path).convert("L")
        return ImageOps.exif_transpose(image)

    array = load_dicom_array(path)
    return Image.fromarray(array, mode="L")


def box_from_ratios(
    width: int,
    height: int,
    left_ratio: float,
    top_ratio: float,
    right_ratio: float,
    bottom_ratio: float,
) -> tuple[int, int, int, int]:
    left = int(width * left_ratio)
    top = int(height * top_ratio)
    right = int(width * right_ratio)
    bottom = int(height * bottom_ratio)

    left = max(0, min(left, width - 2))
    top = max(0, min(top, height - 2))
    right = max(left + 1, min(right, width))
    bottom = max(top + 1, min(bottom, height))
    return left, top, right, bottom


def extract_focus_from_boxes_info(
    image: Image.Image,
    left_box: tuple[int, int, int, int],
    right_box: tuple[int, int, int, int],
) -> tuple[Image.Image, dict[str, object]]:
    left_box = clamp_box(left_box, image.width, image.height)
    right_box = clamp_box(right_box, image.width, image.height)

    left_patch = image.crop(left_box)
    right_patch = image.crop(right_box)

    focus_width = left_patch.width + right_patch.width
    focus_height = max(left_patch.height, right_patch.height)
    focus_image = Image.new("L", (focus_width, focus_height), color=0)
    focus_image.paste(left_patch, (0, 0))
    focus_image.paste(right_patch, (left_patch.width, 0))

    meta: dict[str, object] = {
        "left_box": left_box,
        "right_box": right_box,
        "left_focus_box": (0, 0, left_patch.width, left_patch.height),
        "right_focus_box": (left_patch.width, 0, left_patch.width + right_patch.width, right_patch.height),
        "focus_size": focus_image.size,
        "image_size": image.size,
    }
    return focus_image, meta


def extract_focus_from_boxes(
    image: Image.Image,
    left_box: tuple[int, int, int, int],
    right_box: tuple[int, int, int, int],
) -> Image.Image:
    focus_image, _ = extract_focus_from_boxes_info(image, left_box, right_box)
    return focus_image


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1, x2 = sorted((int(x1), int(x2)))
    y1, y2 = sorted((int(y1), int(y2)))
    x1 = max(0, min(x1, width - 2))
    y1 = max(0, min(y1, height - 2))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return x1, y1, x2, y2


def expand_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    margin_x_ratio: float = 0.12,
    margin_y_ratio: float = 0.12,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    margin_x = int(box_width * margin_x_ratio)
    margin_y = int(box_height * margin_y_ratio)
    return clamp_box((x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y), width, height)


def make_square_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    expand_ratio: float = 0.0,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    side = max(box_width, box_height)
    side = int(round(side * (1.0 + expand_ratio)))

    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    half = side / 2.0

    square = (
        int(round(center_x - half)),
        int(round(center_y - half)),
        int(round(center_x + half)),
        int(round(center_y + half)),
    )
    square = clamp_box(square, width, height)

    sx1, sy1, sx2, sy2 = square
    current_w = sx2 - sx1
    current_h = sy2 - sy1
    if current_w == current_h:
        return square

    side = min(max(current_w, current_h), width, height)
    center_x = (sx1 + sx2) / 2.0
    center_y = (sy1 + sy2) / 2.0
    half = side / 2.0
    return clamp_box(
        (
            int(round(center_x - half)),
            int(round(center_y - half)),
            int(round(center_x + half)),
            int(round(center_y + half)),
        ),
        width,
        height,
    )


def build_joint_center_window_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    *,
    window_ratio: float = 0.55,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = clamp_box(box, width, height)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    fixed_side = int(round(min(width, height) * max(0.05, float(window_ratio))))
    side = max(8, fixed_side, x2 - x1, y2 - y1)
    half = side / 2.0
    return clamp_box(
        (
            int(round(center_x - half)),
            int(round(center_y - half)),
            int(round(center_x + half)),
            int(round(center_y + half)),
        ),
        width,
        height,
    )


def jitter_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    rng: np.random.Generator,
    translate_ratio: float = 0.07,
    scale_ratio: float = 0.1,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    center_x += float(rng.uniform(-translate_ratio, translate_ratio) * box_width)
    center_y += float(rng.uniform(-translate_ratio, translate_ratio) * box_height)
    scale_x = 1.0 + float(rng.uniform(-scale_ratio, scale_ratio))
    scale_y = 1.0 + float(rng.uniform(-scale_ratio, scale_ratio))

    new_width = max(8.0, box_width * scale_x)
    new_height = max(8.0, box_height * scale_y)
    new_box = (
        int(round(center_x - new_width / 2.0)),
        int(round(center_y - new_height / 2.0)),
        int(round(center_x + new_width / 2.0)),
        int(round(center_y + new_height / 2.0)),
    )
    return clamp_box(new_box, width, height)


def shift_box_preserve_size(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    offset_x_ratio: float,
    offset_y_ratio: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    dx = int(round(offset_x_ratio * box_width))
    dy = int(round(offset_y_ratio * box_height))
    dx = max(-x1, min(dx, width - x2))
    dy = max(-y1, min(dy, height - y2))
    return x1 + dx, y1 + dy, x2 + dx, y2 + dy


def build_tta_offsets(num_views: int, shift_ratio: float) -> list[tuple[float, float]]:
    if num_views <= 1:
        return [(0.0, 0.0)]

    offsets: list[tuple[float, float]] = [
        (0.0, 0.0),
        (-shift_ratio, 0.0),
        (shift_ratio, 0.0),
        (0.0, -shift_ratio),
        (0.0, shift_ratio),
    ]
    if num_views <= len(offsets):
        return offsets[:num_views]

    offsets.extend(
        [
            (-shift_ratio, -shift_ratio),
            (-shift_ratio, shift_ratio),
            (shift_ratio, -shift_ratio),
            (shift_ratio, shift_ratio),
        ]
    )
    return offsets[:num_views]


def prepare_joint_patch_info(
    image: Image.Image,
    box: tuple[int, int, int, int],
    output_size: int,
    *,
    margin_x_ratio: float = 0.12,
    margin_y_ratio: float = 0.12,
    jitter: bool = False,
    rng: np.random.Generator | None = None,
    crop_mode: str = "pad",
    crop_translate_offset: tuple[float, float] | None = None,
    joint_center_window_ratio: float = 0.55,
) -> tuple[Image.Image, dict[str, object]]:
    crop_box = clamp_box(box, image.width, image.height)
    if crop_mode in {"joint_center", "joint_center_focus"}:
        crop_box = build_joint_center_window_box(
            crop_box,
            image.width,
            image.height,
            window_ratio=joint_center_window_ratio,
        )
        if jitter and rng is not None:
            crop_box = jitter_box(
                crop_box,
                image.width,
                image.height,
                rng,
                translate_ratio=0.05,
                scale_ratio=0.04,
            )
    else:
        if jitter and rng is not None:
            crop_box = jitter_box(crop_box, image.width, image.height, rng)
        crop_box = expand_box(
            crop_box,
            image.width,
            image.height,
            margin_x_ratio=margin_x_ratio,
            margin_y_ratio=margin_y_ratio,
        )
        if crop_mode in {"square", "square_focus"}:
            crop_box = make_square_box(crop_box, image.width, image.height)
        elif crop_mode != "pad":
            raise ValueError(f"Unsupported crop_mode={crop_mode!r}")
    if crop_translate_offset is not None:
        crop_box = shift_box_preserve_size(
            crop_box,
            image.width,
            image.height,
            offset_x_ratio=float(crop_translate_offset[0]),
            offset_y_ratio=float(crop_translate_offset[1]),
        )

    patch = image.crop(crop_box)
    resized_patch, resize_meta = resize_with_padding_info(patch, output_size)
    if crop_mode in {"square_focus", "joint_center_focus"}:
        resized_patch = apply_soft_focus_window(resized_patch)
    meta: dict[str, object] = {
        "crop_box": crop_box,
        "patch_size": patch.size,
        "resize_meta": resize_meta,
        "output_size": output_size,
        "crop_mode": crop_mode,
        "crop_translate_offset": list(crop_translate_offset) if crop_translate_offset is not None else None,
        "joint_center_window_ratio": float(joint_center_window_ratio),
    }
    return resized_patch, meta


def project_box_to_patch_canvas(
    source_box: tuple[int, int, int, int],
    patch_meta: dict[str, object],
    *,
    mirror_horizontal: bool = False,
) -> tuple[int, int, int, int]:
    crop_x1, crop_y1, crop_x2, crop_y2 = (int(v) for v in patch_meta["crop_box"])
    src_x1, src_y1, src_x2, src_y2 = source_box
    inter_x1 = max(crop_x1, int(src_x1))
    inter_y1 = max(crop_y1, int(src_y1))
    inter_x2 = min(crop_x2, int(src_x2))
    inter_y2 = min(crop_y2, int(src_y2))
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        patch_width, patch_height = patch_meta["patch_size"]
        inter_x1, inter_y1, inter_x2, inter_y2 = 0, 0, int(patch_width), int(patch_height)

    patch_width, patch_height = (int(v) for v in patch_meta["patch_size"])
    resize_meta = patch_meta["resize_meta"]
    resized_width = max(1, int(resize_meta["resized_width"]))
    resized_height = max(1, int(resize_meta["resized_height"]))
    offset_x = int(resize_meta["offset_x"])
    offset_y = int(resize_meta["offset_y"])

    local_x1 = inter_x1 - crop_x1
    local_y1 = inter_y1 - crop_y1
    local_x2 = inter_x2 - crop_x1
    local_y2 = inter_y2 - crop_y1
    scale_x = resized_width / max(1.0, float(patch_width))
    scale_y = resized_height / max(1.0, float(patch_height))

    out_x1 = int(round(offset_x + local_x1 * scale_x))
    out_y1 = int(round(offset_y + local_y1 * scale_y))
    out_x2 = int(round(offset_x + local_x2 * scale_x))
    out_y2 = int(round(offset_y + local_y2 * scale_y))

    canvas_size = int(patch_meta["output_size"])
    out_x1 = max(0, min(out_x1, canvas_size - 2))
    out_y1 = max(0, min(out_y1, canvas_size - 2))
    out_x2 = max(out_x1 + 1, min(out_x2, canvas_size))
    out_y2 = max(out_y1 + 1, min(out_y2, canvas_size))

    if mirror_horizontal:
        mirrored_x1 = canvas_size - out_x2
        mirrored_x2 = canvas_size - out_x1
        out_x1, out_x2 = mirrored_x1, mirrored_x2
    return out_x1, out_y1, out_x2, out_y2


def expand_box_with_ratio(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    expand_ratio: float,
) -> tuple[int, int, int, int]:
    if expand_ratio <= 0.0:
        return clamp_box(box, width, height)
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    margin_x = int(round(box_width * float(expand_ratio)))
    margin_y = int(round(box_height * float(expand_ratio)))
    return clamp_box((x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y), width, height)


def build_soft_box_mask(
    size: int,
    focus_box: tuple[int, int, int, int],
    *,
    blur_radius: float = 4.0,
) -> np.ndarray:
    x1, y1, x2, y2 = clamp_box(focus_box, size, size)
    mask = Image.new("L", (size, size), color=0)
    mask_draw = Image.fromarray(np.zeros((size, size), dtype=np.uint8), mode="L")
    mask_array = np.asarray(mask_draw, dtype=np.uint8).copy()
    mask_array[y1:y2, x1:x2] = 255
    mask = Image.fromarray(mask_array, mode="L")
    if blur_radius > 0.0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
    return np.asarray(mask, dtype=np.float32) / 255.0


def suppress_background_outside_focus(
    image: Image.Image,
    focus_box: tuple[int, int, int, int],
    *,
    outside_keep: float = 0.15,
    blur_radius: float = 6.0,
    fill_percentile: float = 50.0,
) -> Image.Image:
    size = int(image.size[0])
    mask = build_soft_box_mask(size, focus_box, blur_radius=max(1.0, blur_radius))
    array = np.asarray(image, dtype=np.float32)
    blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=float(blur_radius))), dtype=np.float32)
    fill_value = float(np.percentile(array, fill_percentile))
    background = blurred * 0.5 + fill_value * 0.5
    preserved = np.clip(mask + float(outside_keep), 0.0, 1.0)
    blended = array * preserved + background * (1.0 - preserved)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="L")


def canonicalize_joint_patch(image: Image.Image, side: str) -> Image.Image:
    if side.lower() == "right":
        return ImageOps.mirror(image)
    return image


def crop_to_ddh_roi(
    image: Image.Image,
    left_ratio: float = 0.12,
    top_ratio: float = 0.18,
    right_ratio: float = 0.88,
    bottom_ratio: float = 0.95,
) -> Image.Image:
    return image.crop(box_from_ratios(image.width, image.height, left_ratio, top_ratio, right_ratio, bottom_ratio))


def resolve_hip_joint_heuristic_profile(profile_name: str | None) -> str:
    if profile_name is None:
        return "default"
    normalized = str(profile_name).strip().lower()
    if normalized not in HIP_JOINT_HEURISTIC_PROFILES:
        valid = ", ".join(sorted(HIP_JOINT_HEURISTIC_PROFILES))
        raise ValueError(f"Unsupported heuristic_profile={profile_name!r}. Expected one of: {valid}")
    return normalized


def extract_hip_joint_view_info(
    image: Image.Image,
    heuristic_profile: str = "default",
) -> tuple[Image.Image, dict[str, object]]:
    profile_name = resolve_hip_joint_heuristic_profile(heuristic_profile)
    profile = HIP_JOINT_HEURISTIC_PROFILES[profile_name]

    roi_box = box_from_ratios(image.width, image.height, *profile["roi_ratios"])
    roi_image = image.crop(roi_box)
    roi_width, roi_height = roi_image.size

    left_box = box_from_ratios(roi_width, roi_height, *profile["left_ratios"])
    right_box = box_from_ratios(roi_width, roi_height, *profile["right_ratios"])

    boxes_relative_to_roi = bool(profile.get("boxes_relative_to_roi", True))
    if boxes_relative_to_roi:
        left_full_box = (
            roi_box[0] + left_box[0],
            roi_box[1] + left_box[1],
            roi_box[0] + left_box[2],
            roi_box[1] + left_box[3],
        )
        right_full_box = (
            roi_box[0] + right_box[0],
            roi_box[1] + right_box[1],
            roi_box[0] + right_box[2],
            roi_box[1] + right_box[3],
        )
    else:
        left_full_box = left_box
        right_full_box = right_box
    focus_image, focus_meta = extract_focus_from_boxes_info(image, left_full_box, right_full_box)

    meta: dict[str, object] = {
        "heuristic_profile": profile_name,
        "roi_box": roi_box,
        "roi_size": roi_image.size,
        "left_box_roi": left_box,
        "right_box_roi": right_box,
        "left_box": left_full_box,
        "right_box": right_full_box,
        **focus_meta,
    }
    return focus_image, meta


def extract_hip_joint_view(image: Image.Image) -> Image.Image:
    focus_image, _ = extract_hip_joint_view_info(image)
    return focus_image


def resize_with_padding_info(image: Image.Image, size: int) -> tuple[Image.Image, dict[str, int | float]]:
    image = image.copy()
    original_width, original_height = image.width, image.height
    image.thumbnail((size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (size, size), color=0)
    offset = ((size - image.width) // 2, (size - image.height) // 2)
    canvas.paste(image, offset)
    meta = {
        "original_width": original_width,
        "original_height": original_height,
        "resized_width": image.width,
        "resized_height": image.height,
        "offset_x": offset[0],
        "offset_y": offset[1],
        "canvas_size": size,
    }
    return canvas, meta


def resize_with_padding(image: Image.Image, size: int) -> Image.Image:
    canvas, _ = resize_with_padding_info(image, size)
    return canvas


def apply_soft_focus_window(image: Image.Image, min_scale: float = 0.28) -> Image.Image:
    array = np.asarray(image, dtype=np.float32)
    height, width = array.shape
    if min(height, width) < 3:
        return image

    window_y = np.hanning(height).astype(np.float32)
    window_x = np.hanning(width).astype(np.float32)
    window = np.outer(window_y, window_x)
    if float(window.max()) <= 0.0:
        return image

    window = window / float(window.max())
    window = min_scale + (1.0 - min_scale) * window
    fill_value = float(np.median(array))
    blended = array * window + fill_value * (1.0 - window)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="L")


def random_border_mask(
    image: Image.Image,
    rng: np.random.Generator,
    *,
    probability: float = 0.3,
    max_ratio: float = 0.07,
) -> Image.Image:
    if rng.random() >= probability:
        return image

    array = np.asarray(image, dtype=np.uint8).copy()
    fill_value = int(np.median(array))
    height, width = array.shape
    max_x = max(1, int(round(width * max_ratio)))
    max_y = max(1, int(round(height * max_ratio)))

    if rng.random() < 0.5:
        border_width = int(rng.integers(1, max_x + 1))
        array[:, :border_width] = fill_value
    if rng.random() < 0.5:
        border_width = int(rng.integers(1, max_x + 1))
        array[:, width - border_width :] = fill_value
    if rng.random() < 0.2:
        border_height = int(rng.integers(1, max_y + 1))
        array[:border_height, :] = fill_value
    if rng.random() < 0.2:
        border_height = int(rng.integers(1, max_y + 1))
        array[height - border_height :, :] = fill_value

    return Image.fromarray(array, mode="L")


def random_inner_crop_resize(
    image: Image.Image,
    rng: np.random.Generator,
    *,
    probability: float = 0.3,
    max_ratio: float = 0.1,
) -> Image.Image:
    if rng.random() >= probability:
        return image

    width, height = image.size
    max_x = max(1, int(round(width * max_ratio)))
    max_y = max(1, int(round(height * max_ratio)))

    left = int(rng.integers(0, max_x + 1)) if rng.random() < 0.8 else 0
    right = int(rng.integers(0, max_x + 1)) if rng.random() < 0.8 else 0
    top = int(rng.integers(0, max_y + 1)) if rng.random() < 0.4 else 0
    bottom = int(rng.integers(0, max_y + 1)) if rng.random() < 0.4 else 0
    if left == 0 and right == 0 and top == 0 and bottom == 0:
        left = int(rng.integers(1, max_x + 1))

    if left + right >= width - 4 or top + bottom >= height - 4:
        return image

    cropped = image.crop((left, top, width - right, height - bottom))
    return cropped.resize((width, height), Image.Resampling.BILINEAR)


def random_edge_strip_perturbation(
    image: Image.Image,
    rng: np.random.Generator,
    *,
    probability: float = 0.35,
    max_ratio: float = 0.08,
) -> Image.Image:
    if rng.random() >= probability:
        return image

    original = np.asarray(image, dtype=np.float32)
    array = original.copy()
    fill_value = float(np.median(original))
    height, width = array.shape
    max_x = max(1, int(round(width * max_ratio)))
    max_y = max(1, int(round(height * max_ratio)))
    blurred = None
    sides = list(rng.permutation(["left", "right", "top", "bottom"]))
    num_sides = int(rng.integers(1, 3))

    for side in sides[:num_sides]:
        if side in {"left", "right"}:
            strip = int(rng.integers(1, max_x + 1))
        else:
            strip = int(rng.integers(1, max_y + 1))

        mode = int(rng.integers(0, 3))
        if mode == 1 and blurred is None:
            blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=2.5)), dtype=np.float32)

        if side == "left":
            target = (slice(None), slice(0, strip))
            source = (slice(None), slice(strip, min(width, strip * 2)))
        elif side == "right":
            target = (slice(None), slice(width - strip, width))
            source = (slice(None), slice(max(0, width - strip * 2), width - strip))
        elif side == "top":
            target = (slice(0, strip), slice(None))
            source = (slice(strip, min(height, strip * 2)), slice(None))
        else:
            target = (slice(height - strip, height), slice(None))
            source = (slice(max(0, height - strip * 2), height - strip), slice(None))

        if mode == 0:
            noise = rng.normal(loc=fill_value, scale=10.0, size=array[target].shape)
            array[target] = np.clip(noise, 0, 255)
        elif mode == 1 and blurred is not None:
            array[target] = blurred[target]
        else:
            source_patch = original[source]
            if source_patch.size == 0:
                continue
            array[target] = np.resize(source_patch, array[target].shape)

    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L")


def random_erasing(
    image: Image.Image,
    rng: np.random.Generator,
    *,
    probability: float = 0.15,
    min_area_ratio: float = 0.02,
    max_area_ratio: float = 0.06,
) -> Image.Image:
    if rng.random() >= probability:
        return image

    array = np.asarray(image, dtype=np.uint8).copy()
    height, width = array.shape
    area = height * width
    erase_area = int(area * float(rng.uniform(min_area_ratio, max_area_ratio)))
    aspect_ratio = float(rng.uniform(0.6, 1.8))
    erase_height = int(round(np.sqrt(erase_area / aspect_ratio)))
    erase_width = int(round(np.sqrt(erase_area * aspect_ratio)))
    erase_height = max(4, min(erase_height, height - 1))
    erase_width = max(4, min(erase_width, width - 1))

    top = int(rng.integers(0, max(1, height - erase_height)))
    left = int(rng.integers(0, max(1, width - erase_width)))
    patch = array[top : top + erase_height, left : left + erase_width]
    fill_value = int(np.median(array))
    noise = rng.normal(loc=fill_value, scale=8.0, size=patch.shape)
    array[top : top + erase_height, left : left + erase_width] = np.clip(noise, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="L")


def apply_train_augmentations(
    image: Image.Image,
    rng: np.random.Generator,
    *,
    anti_edge_strength: float = 0.0,
) -> Image.Image:
    image = image.copy()
    anti_edge_strength = max(0.0, float(anti_edge_strength))

    if rng.random() < 0.4:
        angle = float(rng.uniform(-6.0, 6.0))
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)

    if anti_edge_strength > 0.0:
        image = random_inner_crop_resize(
            image,
            rng,
            probability=min(0.65, 0.2 + anti_edge_strength * 0.3),
            max_ratio=min(0.18, 0.06 + anti_edge_strength * 0.06),
        )
        image = random_edge_strip_perturbation(
            image,
            rng,
            probability=min(0.75, 0.25 + anti_edge_strength * 0.35),
            max_ratio=min(0.12, 0.05 + anti_edge_strength * 0.04),
        )
        image = random_border_mask(
            image,
            rng,
            probability=min(0.7, 0.25 + anti_edge_strength * 0.25),
            max_ratio=min(0.1, 0.05 + anti_edge_strength * 0.03),
        )
    else:
        image = random_border_mask(image, rng)

    image = random_erasing(image, rng)

    if rng.random() < 0.3:
        radius = float(rng.uniform(0.5, 1.8))
        image = image.filter(ImageFilter.GaussianBlur(radius=radius))

    if rng.random() < 0.5:
        contrast = float(rng.uniform(0.9, 1.15))
        image = ImageEnhance.Contrast(image).enhance(contrast)

    if rng.random() < 0.5:
        brightness = float(rng.uniform(0.95, 1.08))
        image = ImageEnhance.Brightness(image).enhance(brightness)

    if rng.random() < 0.25:
        sharpness = float(rng.uniform(0.85, 1.15))
        image = ImageEnhance.Sharpness(image).enhance(sharpness)

    return image


def image_to_tensor(image: Image.Image) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array[None, :, :]
