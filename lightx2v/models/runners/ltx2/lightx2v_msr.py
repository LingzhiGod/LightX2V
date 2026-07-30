from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ALLOWED_REFERENCE_FRAMES = (17, 25, 33, 41, 49, 57, 65)


def latent_count(frame_count: int) -> int:
    if frame_count not in ALLOWED_REFERENCE_FRAMES:
        raise ValueError("invalid MSR reference frame count")
    return (frame_count - 1) // 8 + 1


def allocate_latent_slots(
    subject_count: int,
    frame_count: int,
) -> list[int]:
    available = latent_count(frame_count) - 1
    if not 1 <= subject_count <= 4 or available < subject_count:
        raise ValueError(
            "reference frame budget is too small for all subjects"
        )

    counts = [1] * subject_count
    extra = available - subject_count
    if extra > 0:
        counts[0] += 1
        extra -= 1

    index = 1
    while (
        extra > 0
        and subject_count > 1
        and any(count < 2 for count in counts[1:])
    ):
        if counts[index] < 2:
            counts[index] += 1
            extra -= 1
        index = index + 1 if index + 1 < subject_count else 1

    if extra > 0 and counts[0] < 3:
        counts[0] += 1
        extra -= 1

    index = 0
    while extra > 0:
        counts[index] += 1
        extra -= 1
        index = (index + 1) % subject_count
    return counts


def latent_to_frame_range(
    latent_start: int,
    latent_end: int,
) -> tuple[int, int]:
    frame_start = (
        0 if latent_start <= 0 else 1 + (int(latent_start) - 1) * 8
    )
    frame_end = 0 if latent_end <= 0 else int(latent_end) * 8
    return frame_start, frame_end


def fit_subject(image: Image.Image, *, width: int, height: int) -> Image.Image:
    source = image.convert("RGB")
    scale = min(width / source.width, height / source.height)
    resized_size = (
        max(1, min(width, round(source.width * scale))),
        max(1, min(height, round(source.height * scale))),
    )
    resized = source.resize(resized_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), "white")
    offset = (
        (width - resized.width) // 2,
        (height - resized.height) // 2,
    )
    canvas.paste(resized, offset)
    return canvas


def fit_background(
    image: Image.Image,
    *,
    width: int,
    height: int,
) -> Image.Image:
    source = image.convert("RGB")
    scale = max(width / source.width, height / source.height)
    resized_size = (
        max(width, round(source.width * scale)),
        max(height, round(source.height * scale)),
    )
    resized = source.resize(resized_size, Image.Resampling.LANCZOS)
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def build_reference_frames(
    *,
    subject_paths: list[str],
    background_path: str,
    width: int,
    height: int,
    frame_count: int,
) -> np.ndarray:
    counts = allocate_latent_slots(len(subject_paths), frame_count)
    subjects = [
        _load_and_fit(path, width, height, subject=True)
        for path in subject_paths
    ]
    background = _load_and_fit(
        background_path,
        width,
        height,
        subject=False,
    )
    background_array = np.asarray(background, dtype=np.uint8)
    frames = [background_array] * frame_count

    cursor = 0
    for image, count in zip(subjects, counts):
        start, end = latent_to_frame_range(
            cursor,
            cursor + count - 1,
        )
        cursor += count
        image_array = np.asarray(image, dtype=np.uint8)
        for frame_index in range(start, min(frame_count - 1, end) + 1):
            frames[frame_index] = image_array

    return np.ascontiguousarray(np.stack(frames), dtype=np.uint8)


def _load_and_fit(
    path: str,
    width: int,
    height: int,
    *,
    subject: bool,
) -> Image.Image:
    with Image.open(Path(path)) as image:
        image.load()
        if subject:
            return fit_subject(image, width=width, height=height)
        return fit_background(image, width=width, height=height)
