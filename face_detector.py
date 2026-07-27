"""SCRFD 人脸检测、结果平滑、ROI 生成与颜色均值提取。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import cv2
import numpy as np

import config


@dataclass
class FaceResult:
    """统一的单人脸检测结果，bbox 固定使用 ``[x1, y1, x2, y2]``。"""

    bbox: np.ndarray
    keypoints: np.ndarray
    score: float

    def copy(self) -> "FaceResult":
        return FaceResult(self.bbox.copy(), self.keypoints.copy(), float(self.score))


@dataclass
class ROIColorSample:
    """单个 ROI 的 RGB 均值及有效像素比例。"""

    rgb: np.ndarray | None
    valid_ratio: float

    @property
    def valid(self) -> bool:
        return self.rgb is not None


def clip_bbox(bbox: np.ndarray, image_shape: tuple[int, ...]) -> np.ndarray | None:
    """把 xyxy 人脸框裁剪到图像边界；无面积时返回 ``None``。"""

    values = np.asarray(bbox, dtype=np.float64).reshape(-1)
    if values.size != 4 or not np.all(np.isfinite(values)) or len(image_shape) < 2:
        return None
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        return None
    x1 = float(np.clip(values[0], 0, width))
    y1 = float(np.clip(values[1], 0, height))
    x2 = float(np.clip(values[2], 0, width))
    y2 = float(np.clip(values[3], 0, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def xyxy_to_xywh(bbox: np.ndarray) -> np.ndarray:
    """显式地把 xyxy 转为 xywh。"""

    values = np.asarray(bbox, dtype=np.float64).reshape(4)
    return np.array(
        [values[0], values[1], values[2] - values[0], values[3] - values[1]],
        dtype=np.float64,
    )


def bbox_iou(first: np.ndarray, second: np.ndarray) -> float:
    """计算两个 xyxy 框的交并比。"""

    a = np.asarray(first, dtype=np.float64).reshape(4)
    b = np.asarray(second, dtype=np.float64).reshape(4)
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


class FaceDetector:
    """只初始化一次 InsightFace SCRFD 检测模块。"""

    def __init__(self) -> None:
        try:
            from insightface.app import FaceAnalysis
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "无法导入 InsightFace。请在 rppg 环境中安装 requirements.txt。"
            ) from exc

        try:
            self._app = FaceAnalysis(
                name=config.SCRFD_MODEL_NAME,
                allowed_modules=["detection"],
                providers=config.SCRFD_PROVIDERS,
            )
            self._app.prepare(
                ctx_id=config.SCRFD_CTX_ID,
                det_size=config.SCRFD_DETECTION_SIZE,
                det_thresh=config.SCRFD_DETECTION_THRESHOLD,
            )
        except Exception as exc:  # InsightFace/ONNX 会抛出多种第三方异常
            raise RuntimeError(
                "SCRFD 模型初始化失败。请检查网络、模型缓存和 onnxruntime 安装。"
            ) from exc

    def detect(self, bgr_frame: np.ndarray) -> FaceResult | None:
        """检测画面中面积最大的人脸，返回已裁边界的结果。"""

        if (
            not isinstance(bgr_frame, np.ndarray)
            or bgr_frame.ndim != 3
            or bgr_frame.shape[2] != 3
            or bgr_frame.size == 0
        ):
            return None
        faces = self._app.get(bgr_frame)
        if not faces:
            return None

        def face_bbox(face: Any) -> np.ndarray:
            value = face.bbox if hasattr(face, "bbox") else face["bbox"]
            return np.asarray(value, dtype=np.float64).reshape(4)

        largest = max(
            faces,
            key=lambda face: max(0.0, face_bbox(face)[2] - face_bbox(face)[0])
            * max(0.0, face_bbox(face)[3] - face_bbox(face)[1]),
        )
        bbox = clip_bbox(face_bbox(largest), bgr_frame.shape)
        if bbox is None:
            return None
        width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if width < config.MIN_FACE_WIDTH or height < config.MIN_FACE_HEIGHT:
            return None

        keypoints_value = (
            largest.kps if hasattr(largest, "kps") else largest.get("kps")
        )
        if keypoints_value is None:
            return None
        keypoints = np.asarray(keypoints_value, dtype=np.float64)
        if keypoints.shape != (5, 2) or not np.all(np.isfinite(keypoints)):
            return None
        keypoints[:, 0] = np.clip(keypoints[:, 0], 0, bgr_frame.shape[1] - 1)
        keypoints[:, 1] = np.clip(keypoints[:, 1], 0, bgr_frame.shape[0] - 1)
        score = (
            float(largest.det_score)
            if hasattr(largest, "det_score")
            else float(largest.get("det_score", 0.0))
        )
        return FaceResult(bbox=bbox, keypoints=keypoints, score=score)


class FaceSmoother:
    """对人脸框和 5 点执行 EMA，并管理连续丢失状态。"""

    def __init__(
        self,
        bbox_alpha: float = config.BBOX_SMOOTH_ALPHA,
        keypoint_alpha: float = config.KEYPOINT_SMOOTH_ALPHA,
        max_missing_frames: int = config.MAX_MISSING_FRAMES,
    ) -> None:
        if not 0.0 < bbox_alpha <= 1.0 or not 0.0 < keypoint_alpha <= 1.0:
            raise ValueError("平滑系数必须位于 (0, 1]。")
        self.bbox_alpha = bbox_alpha
        self.keypoint_alpha = keypoint_alpha
        self.max_missing_frames = max_missing_frames
        self._current: FaceResult | None = None
        self.missing_frames = 0

    @property
    def current(self) -> FaceResult | None:
        return self._current.copy() if self._current is not None else None

    def update(self, result: FaceResult) -> FaceResult:
        """加入检测结果；疑似换人/大位移时放弃旧历史。"""

        bbox = np.asarray(result.bbox, dtype=np.float64)
        keypoints = np.asarray(result.keypoints, dtype=np.float64)
        if bbox.shape != (4,) or keypoints.shape != (5, 2):
            raise ValueError("FaceResult 必须包含 shape=(4,) 的 bbox 和 shape=(5,2) 的关键点。")
        if not np.all(np.isfinite(bbox)) or not np.all(np.isfinite(keypoints)):
            raise ValueError("FaceResult 不能包含 NaN 或无穷值。")

        incoming = FaceResult(bbox.copy(), keypoints.copy(), float(result.score))
        if self._current is None or self._is_abrupt_change(self._current.bbox, bbox):
            self._current = incoming
        else:
            self._current = FaceResult(
                bbox=self.bbox_alpha * bbox
                + (1.0 - self.bbox_alpha) * self._current.bbox,
                keypoints=self.keypoint_alpha * keypoints
                + (1.0 - self.keypoint_alpha) * self._current.keypoints,
                score=float(result.score),
            )
        self.missing_frames = 0
        return self._current.copy()

    def mark_missing(self) -> bool:
        """记录一次检测丢失；达到阈值时清空并返回 ``True``。"""

        self.missing_frames += 1
        if self.missing_frames >= self.max_missing_frames:
            self.reset()
            return True
        return False

    def reset(self) -> None:
        self._current = None
        self.missing_frames = 0

    @staticmethod
    def _is_abrupt_change(previous: np.ndarray, current: np.ndarray) -> bool:
        if bbox_iou(previous, current) >= config.SMOOTHER_RESET_IOU:
            return False
        previous_center = np.array(
            [(previous[0] + previous[2]) / 2, (previous[1] + previous[3]) / 2]
        )
        current_center = np.array(
            [(current[0] + current[2]) / 2, (current[1] + current[3]) / 2]
        )
        diagonal = np.hypot(previous[2] - previous[0], previous[3] - previous[1])
        return bool(
            diagonal <= 0
            or np.linalg.norm(current_center - previous_center) / diagonal
            > config.SMOOTHER_RESET_CENTER_RATIO
        )


def generate_rois(
    bbox: np.ndarray,
    image_shape: tuple[int, ...],
    keypoints: np.ndarray | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """按人脸框比例生成三块 ROI；keypoints 参数为后续精定位预留。"""

    del keypoints
    clipped = clip_bbox(bbox, image_shape)
    if clipped is None:
        return {}
    face_width = clipped[2] - clipped[0]
    face_height = clipped[3] - clipped[1]
    rois: dict[str, tuple[int, int, int, int]] = {}
    for name, (rx1, ry1, rx2, ry2) in config.ROI_RATIOS.items():
        candidate = np.array(
            [
                clipped[0] + rx1 * face_width,
                clipped[1] + ry1 * face_height,
                clipped[0] + rx2 * face_width,
                clipped[1] + ry2 * face_height,
            ]
        )
        roi = clip_bbox(candidate, image_shape)
        if roi is None:
            continue
        x1, y1 = int(np.floor(roi[0])), int(np.floor(roi[1]))
        x2, y2 = int(np.ceil(roi[2])), int(np.ceil(roi[3]))
        x2, y2 = min(x2, image_shape[1]), min(y2, image_shape[0])
        if x2 - x1 >= config.MIN_ROI_SIZE and y2 - y1 >= config.MIN_ROI_SIZE:
            rois[name] = (x1, y1, x2, y2)
    return rois


def extract_roi_rgb(
    bgr_frame: np.ndarray,
    roi: tuple[int, int, int, int],
) -> ROIColorSample:
    """过滤过暗、过亮和明显高光像素后，返回 RGB 顺序的均值。"""

    if (
        not isinstance(bgr_frame, np.ndarray)
        or bgr_frame.ndim != 3
        or bgr_frame.shape[2] != 3
        or len(roi) != 4
    ):
        return ROIColorSample(None, 0.0)
    clipped = clip_bbox(np.asarray(roi, dtype=np.float64), bgr_frame.shape)
    if clipped is None:
        return ROIColorSample(None, 0.0)
    x1, y1 = int(np.floor(clipped[0])), int(np.floor(clipped[1]))
    x2, y2 = int(np.ceil(clipped[2])), int(np.ceil(clipped[3]))
    patch = bgr_frame[y1:y2, x1:x2]
    if patch.size == 0:
        return ROIColorSample(None, 0.0)

    pixels = patch.reshape(-1, 3).astype(np.float64)
    per_pixel_min = np.min(pixels, axis=1)
    per_pixel_max = np.max(pixels, axis=1)
    valid_mask = (
        (per_pixel_min > config.MIN_PIXEL_VALUE)
        & (per_pixel_max < config.MAX_PIXEL_VALUE)
        & ((per_pixel_max - per_pixel_min) < config.MAX_HIGHLIGHT_SPREAD)
    )
    valid_ratio = float(np.mean(valid_mask))
    if valid_ratio < config.MIN_VALID_PIXEL_RATIO or not np.any(valid_mask):
        return ROIColorSample(None, valid_ratio)

    mean_bgr = np.mean(pixels[valid_mask], axis=0)
    mean_rgb = mean_bgr[::-1].copy()
    if not np.all(np.isfinite(mean_rgb)):
        return ROIColorSample(None, valid_ratio)
    return ROIColorSample(mean_rgb, valid_ratio)


def extract_roi_samples(
    bgr_frame: np.ndarray,
    rois: Mapping[str, tuple[int, int, int, int]],
) -> tuple[dict[str, ROIColorSample], np.ndarray | None]:
    """分别计算 ROI 颜色并融合所有有效 ROI。"""

    samples = {
        name: extract_roi_rgb(bgr_frame, roi) for name, roi in rois.items()
    }
    valid_values = [
        sample.rgb for sample in samples.values() if sample.rgb is not None
    ]
    if len(valid_values) < config.MIN_VALID_ROI_COUNT:
        return samples, None
    combined = np.mean(np.asarray(valid_values, dtype=np.float64), axis=0)
    return samples, combined
