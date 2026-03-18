"""Геометрические вспомогательные функции, общие для интерактивных инструментов и сервисов экспорта"""

from __future__ import annotations


def transformed_image_size(width: int, height: int, quarter_turns: int) -> tuple[int, int]:
    turns = quarter_turns % 4
    if turns in {0, 2}:
        return width, height
    return height, width


def transform_point(
    x: float,
    y: float,
    width: int,
    height: int,
    quarter_turns: int,
    mirror_horizontal: bool,
) -> tuple[float, float]:
    turns = quarter_turns % 4
    transformed_width, _ = transformed_image_size(width, height, turns)

    if turns == 0:
        new_x, new_y = x, y
    elif turns == 1:
        new_x, new_y = height - y, x
    elif turns == 2:
        new_x, new_y = width - x, height - y
    else:
        new_x, new_y = y, width - x

    if mirror_horizontal:
        new_x = transformed_width - new_x
    return new_x, new_y


def inverse_transform_point(
    x: float,
    y: float,
    width: int,
    height: int,
    quarter_turns: int,
    mirror_horizontal: bool,
) -> tuple[float, float]:
    turns = quarter_turns % 4
    transformed_width, _ = transformed_image_size(width, height, turns)
    unmirrored_x = transformed_width - x if mirror_horizontal else x

    if turns == 0:
        return unmirrored_x, y
    if turns == 1:
        return y, height - unmirrored_x
    if turns == 2:
        return width - unmirrored_x, height - y
    return width - y, unmirrored_x


def clamp_point_to_image(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    return (
        min(max(float(x), 0.0), float(width)),
        min(max(float(y), 0.0), float(height)),
    )
