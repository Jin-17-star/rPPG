"""OpenCV 实时界面与信号面板绘制。"""

from __future__ import annotations

from typing import Mapping

import cv2
import numpy as np

import config
from face_detector import FaceResult
from rppg_processor import AnalysisSnapshot


def draw_outlined_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """绘制有黑色描边的单行文字，并将起点限制在画面内。"""

    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_width, text_height = cv2.getTextSize(
        text, font, scale, thickness
    )[0]
    x = int(np.clip(origin[0], 2, max(2, width - text_width - 2)))
    y = int(np.clip(origin[1], 15, max(15, height - 3)))
    y = max(y, text_height + 2)
    cv2.putText(
        image, text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA
    )
    cv2.putText(
        image, text, (x, y), font, scale, color, thickness, cv2.LINE_AA
    )


def _draw_polyline(
    image: np.ndarray,
    values: np.ndarray,
    rect: tuple[int, int, int, int],
    color: tuple[int, int, int],
) -> None:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return
    x1, y1, x2, y2 = rect
    low, high = float(np.min(finite)), float(np.max(finite))
    if high - low < np.finfo(float).eps:
        return
    x_positions = np.linspace(x1, x2, values.size)
    normalized = (values - low) / (high - low)
    y_positions = y2 - normalized * (y2 - y1)
    points = np.column_stack([x_positions, y_positions])
    points = np.nan_to_num(points, nan=0.0).astype(np.int32)
    cv2.polylines(image, [points], False, color, 1, cv2.LINE_AA)


def draw_signal_panel(image: np.ndarray, snapshot: AnalysisSnapshot) -> None:
    """在主窗口底部绘制原始/滤波信号与功率谱。"""

    height, width = image.shape[:2]
    panel_height = max(150, min(220, height // 3))
    top = height - panel_height
    overlay = image.copy()
    cv2.rectangle(overlay, (0, top), (width, height), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.85, image, 0.15, 0, image)

    margin = 12
    gap = 20
    chart_width = (width - 2 * margin - gap) // 2
    signal_rect = (margin, top + 35, margin + chart_width, height - 16)
    spectrum_rect = (
        margin + chart_width + gap,
        top + 35,
        width - margin,
        height - 16,
    )
    cv2.rectangle(
        image,
        (signal_rect[0], signal_rect[1]),
        (signal_rect[2], signal_rect[3]),
        (95, 95, 95),
        1,
    )
    cv2.rectangle(
        image,
        (spectrum_rect[0], spectrum_rect[1]),
        (spectrum_rect[2], spectrum_rect[3]),
        (95, 95, 95),
        1,
    )
    draw_outlined_text(
        image,
        "GREEN raw / filtered",
        (signal_rect[0], top + 24),
        scale=0.45,
    )
    draw_outlined_text(
        image, "Welch power spectrum", (spectrum_rect[0], top + 24), scale=0.45
    )
    _draw_polyline(image, snapshot.raw_signal, signal_rect, (80, 220, 80))
    _draw_polyline(image, snapshot.filtered_signal, signal_rect, (0, 220, 255))

    if snapshot.frequencies.size and snapshot.power_spectrum.size:
        band = (snapshot.frequencies >= config.MIN_BPM / 60.0) & (
            snapshot.frequencies <= config.MAX_BPM / 60.0
        )
        _draw_polyline(
            image,
            snapshot.power_spectrum[band],
            spectrum_rect,
            (255, 180, 50),
        )
        if snapshot.raw_bpm is not None:
            fraction = (snapshot.raw_bpm - config.MIN_BPM) / (
                config.MAX_BPM - config.MIN_BPM
            )
            peak_x = int(
                spectrum_rect[0]
                + np.clip(fraction, 0.0, 1.0)
                * (spectrum_rect[2] - spectrum_rect[0])
            )
            cv2.line(
                image,
                (peak_x, spectrum_rect[1]),
                (peak_x, spectrum_rect[3]),
                (0, 80, 255),
                1,
            )
    bpm_text = (
        f"BPM {snapshot.smoothed_bpm:.1f}"
        if snapshot.smoothed_bpm is not None
        else "BPM --"
    )
    draw_outlined_text(
        image,
        bpm_text,
        (spectrum_rect[2] - 100, top + 24),
        color=(80, 255, 80),
        scale=0.45,
    )


def draw_interface(
    bgr_frame: np.ndarray,
    *,
    face: FaceResult | None,
    rois: Mapping[str, tuple[int, int, int, int]],
    fps: float,
    state: str,
    duration: float,
    snapshot: AnalysisSnapshot,
    show_signal_panel: bool,
    status_message: str = "",
) -> np.ndarray:
    """复制原始分析帧并绘制全部界面元素。"""

    canvas = bgr_frame.copy()
    if face is not None:
        x1, y1, x2, y2 = np.rint(face.bbox).astype(int)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), config.FACE_COLOR, 2)
        for point in face.keypoints:
            px, py = np.rint(point).astype(int)
            cv2.circle(canvas, (px, py), 3, config.KEYPOINT_COLOR, -1, cv2.LINE_AA)
        draw_outlined_text(
            canvas,
            f"SCRFD {face.score:.2f}",
            (x1, max(18, y1 - 7)),
            color=config.FACE_COLOR,
        )

    for name, (x1, y1, x2, y2) in rois.items():
        color = config.ROI_COLORS.get(name, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        draw_outlined_text(
            canvas,
            name,
            (x1, max(18, y1 - 5)),
            color=color,
            scale=0.45,
        )

    visible_bpm = (
        snapshot.smoothed_bpm
        if snapshot.quality.level in {"GOOD", "FAIR"}
        else None
    )
    lines = [
        f"FPS: {fps:.1f}",
        f"State: {state}",
        f"Method: {config.RPPG_METHOD}",
        f"Collected: {duration:.1f}/{config.MIN_MEASURE_SECONDS:.0f}s",
        f"BPM: {visible_bpm:.1f}" if visible_bpm is not None else "BPM: --",
        f"Quality: {snapshot.quality.level} ({snapshot.quality.score:.0f})",
        snapshot.quality.message,
    ]
    if status_message:
        lines.append(status_message)
    quality_color = {
        "GOOD": (80, 255, 80),
        "FAIR": (0, 220, 255),
        "POOR": (0, 130, 255),
        "INVALID": (100, 100, 255),
    }.get(snapshot.quality.level, (255, 255, 255))
    for index, line in enumerate(lines):
        draw_outlined_text(
            canvas,
            line,
            (12, 25 + index * 23),
            color=quality_color if index >= 4 else (255, 255, 255),
        )

    if show_signal_panel:
        draw_signal_panel(canvas, snapshot)
    help_y = canvas.shape[0] - (235 if show_signal_panel else 14)
    draw_outlined_text(
        canvas,
        "S start  D panel  F CSV  R reset  C camera  Esc quit",
        (12, help_y),
        scale=0.45,
    )
    return canvas
