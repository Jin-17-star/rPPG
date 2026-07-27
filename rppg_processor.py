"""RGB 时间窗、GREEN 信号处理、Welch 心率估计和 CSV 记录。"""

from __future__ import annotations

import csv
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy import signal

import config
from face_detector import FaceResult, ROIColorSample


@dataclass
class HeartRateResult:
    """Welch 心率估计结果。"""

    bpm: float | None
    peak_frequency_hz: float | None
    peak_power: float
    frequencies: np.ndarray
    power_spectrum: np.ndarray
    valid: bool
    message: str


@dataclass
class SignalQuality:
    """0~100 的信号质量及离散等级。"""

    score: float
    level: str
    message: str


@dataclass
class AnalysisSnapshot:
    """一次完整 rPPG 分析产生的可显示数据。"""

    timestamps: np.ndarray = field(default_factory=lambda: np.empty(0))
    raw_signal: np.ndarray = field(default_factory=lambda: np.empty(0))
    uniform_times: np.ndarray = field(default_factory=lambda: np.empty(0))
    filtered_signal: np.ndarray = field(default_factory=lambda: np.empty(0))
    frequencies: np.ndarray = field(default_factory=lambda: np.empty(0))
    power_spectrum: np.ndarray = field(default_factory=lambda: np.empty(0))
    raw_bpm: float | None = None
    smoothed_bpm: float | None = None
    quality: SignalQuality = field(
        default_factory=lambda: SignalQuality(0.0, "INVALID", "正在积累信号")
    )
    effective_fps: float | None = None


class RGBSignalBuffer:
    """按真实时间长度维护 combined RGB 及各 ROI 颜色。"""

    def __init__(self, max_seconds: float = config.BUFFER_SECONDS) -> None:
        if max_seconds <= 0:
            raise ValueError("滑动窗口长度必须大于 0。")
        self.max_seconds = float(max_seconds)
        self._timestamps: deque[float] = deque()
        self._combined_rgb: deque[np.ndarray] = deque()
        self._roi_rgb: deque[dict[str, np.ndarray | None]] = deque()

    def append(
        self,
        timestamp: float,
        combined_rgb: np.ndarray,
        roi_samples: Mapping[str, ROIColorSample] | None = None,
    ) -> bool:
        """加入一个有效样本；非法值被拒绝而不是污染缓冲区。"""

        rgb = np.asarray(combined_rgb, dtype=np.float64)
        if (
            not np.isfinite(timestamp)
            or rgb.shape != (3,)
            or not np.all(np.isfinite(rgb))
        ):
            return False
        if self._timestamps and timestamp <= self._timestamps[-1]:
            return False
        roi_values: dict[str, np.ndarray | None] = {}
        for name in config.ROI_RATIOS:
            sample = roi_samples.get(name) if roi_samples is not None else None
            roi_values[name] = (
                sample.rgb.copy()
                if sample is not None and sample.rgb is not None
                else None
            )
        self._timestamps.append(float(timestamp))
        self._combined_rgb.append(rgb.copy())
        self._roi_rgb.append(roi_values)
        cutoff = timestamp - self.max_seconds
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
            self._combined_rgb.popleft()
            self._roi_rgb.popleft()
        return True

    def clear(self) -> None:
        self._timestamps.clear()
        self._combined_rgb.clear()
        self._roi_rgb.clear()

    def duration(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        return float(self._timestamps[-1] - self._timestamps[0])

    def is_ready(self) -> bool:
        return (
            self.duration() >= config.MIN_MEASURE_SECONDS
            and len(self._timestamps) >= config.MIN_SIGNAL_SAMPLES
        )

    def get_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        timestamps = np.asarray(self._timestamps, dtype=np.float64)
        if not self._combined_rgb:
            return timestamps, np.empty((0, 3), dtype=np.float64)
        return timestamps, np.vstack(self._combined_rgb).astype(np.float64)


def extract_rppg(
    rgb_signal: np.ndarray,
    method: str = config.RPPG_METHOD,
) -> np.ndarray:
    """由 RGB 序列提取 rPPG；第一版只实现 GREEN。"""

    rgb = np.asarray(rgb_signal, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("rgb_signal 必须是 shape=(N, 3) 的数组。")
    if rgb.shape[0] < 2:
        raise ValueError("RGB 数据长度不足。")
    if not np.all(np.isfinite(rgb)):
        raise ValueError("RGB 数据包含 NaN 或无穷值。")
    if method.upper() != "GREEN":
        raise NotImplementedError(f"尚未实现 rPPG 方法：{method}")
    channel_means = np.mean(rgb, axis=0)
    if np.any(np.abs(channel_means) < np.finfo(np.float64).eps):
        raise ValueError("RGB 通道均值不能为 0。")
    normalized_rgb = rgb / channel_means - 1.0
    green = normalized_rgb[:, 1]
    if not np.all(np.isfinite(green)):
        raise ValueError("GREEN 信号包含非法数值。")
    return green


def resample_uniform(
    timestamps: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """排序、合并重复时间戳，并线性重采样到均匀时间轴。"""

    times = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    data = np.asarray(values, dtype=np.float64)
    if data.ndim not in (1, 2) or data.shape[0] != times.size:
        return np.empty(0), np.empty(0), None
    if times.size < 3 or not np.all(np.isfinite(times)) or not np.all(np.isfinite(data)):
        return np.empty(0), np.empty(0), None

    order = np.argsort(times, kind="stable")
    sorted_times = times[order]
    sorted_data = data[order]
    unique_times, inverse, counts = np.unique(
        sorted_times, return_inverse=True, return_counts=True
    )
    if unique_times.size < 3:
        return np.empty(0), np.empty(0), None

    if data.ndim == 1:
        sums = np.zeros(unique_times.size, dtype=np.float64)
        np.add.at(sums, inverse, sorted_data)
        unique_data = sums / counts
    else:
        sums = np.zeros((unique_times.size, data.shape[1]), dtype=np.float64)
        np.add.at(sums, inverse, sorted_data)
        unique_data = sums / counts[:, None]

    deltas = np.diff(unique_times)
    positive_deltas = deltas[deltas > 0]
    duration = float(unique_times[-1] - unique_times[0])
    if positive_deltas.size < 2 or duration <= 0:
        return np.empty(0), np.empty(0), None
    effective_fps = float(1.0 / np.median(positive_deltas))
    if (
        not np.isfinite(effective_fps)
        or effective_fps < config.MIN_EFFECTIVE_FPS
        or effective_fps > config.MAX_EFFECTIVE_FPS
    ):
        return np.empty(0), np.empty(0), None
    sample_count = int(np.floor(duration * effective_fps)) + 1
    if sample_count < config.MIN_SIGNAL_SAMPLES:
        return np.empty(0), np.empty(0), None
    uniform_times = np.linspace(
        unique_times[0], unique_times[-1], sample_count, dtype=np.float64
    )
    if data.ndim == 1:
        resampled = np.interp(uniform_times, unique_times, unique_data)
    else:
        resampled = np.column_stack(
            [
                np.interp(uniform_times, unique_times, unique_data[:, channel])
                for channel in range(unique_data.shape[1])
            ]
        )
    return uniform_times, resampled, effective_fps


def bandpass_filter(
    rppg_signal: np.ndarray,
    sample_rate: float,
) -> tuple[np.ndarray | None, str]:
    """去趋势后执行 Butterworth 零相位带通；失败时返回错误状态。"""

    values = np.asarray(rppg_signal, dtype=np.float64).reshape(-1)
    if (
        values.size < config.MIN_SIGNAL_SAMPLES
        or not np.all(np.isfinite(values))
        or not np.isfinite(sample_rate)
        or sample_rate <= 0
    ):
        return None, "信号过短或包含非法数值"
    low_hz, high_hz = config.MIN_BPM / 60.0, config.MAX_BPM / 60.0
    nyquist = sample_rate / 2.0
    if not 0.0 < low_hz < high_hz < nyquist:
        return None, "采样率不足以支持目标带通范围"
    detrended = signal.detrend(values, type="linear")
    detrended -= np.mean(detrended)
    if np.std(detrended) < config.MIN_SIGNAL_STD:
        return None, "信号近似常数"
    try:
        sos = signal.butter(
            config.FILTER_ORDER,
            [low_hz, high_hz],
            btype="bandpass",
            fs=sample_rate,
            output="sos",
        )
        filtered = signal.sosfiltfilt(sos, detrended)
    except (ValueError, FloatingPointError) as exc:
        return None, f"带通滤波失败：{exc}"
    if filtered.shape != values.shape or not np.all(np.isfinite(filtered)):
        return None, "带通滤波产生非法结果"
    return filtered, "OK"


def invalid_heart_rate(message: str) -> HeartRateResult:
    """构造统一的无效心率结果。"""

    return HeartRateResult(
        bpm=None,
        peak_frequency_hz=None,
        peak_power=0.0,
        frequencies=np.empty(0),
        power_spectrum=np.empty(0),
        valid=False,
        message=message,
    )


def estimate_heart_rate(
    filtered_signal: np.ndarray,
    sample_rate: float,
) -> HeartRateResult:
    """使用 Welch 功率谱在合法心率频带内寻找主峰。"""

    values = np.asarray(filtered_signal, dtype=np.float64).reshape(-1)
    if (
        values.size < config.MIN_SIGNAL_SAMPLES
        or not np.all(np.isfinite(values))
        or not np.isfinite(sample_rate)
        or sample_rate <= 0
    ):
        return invalid_heart_rate("心率估计数据不足或含非法数值")
    if np.std(values) < config.MIN_SIGNAL_STD:
        return invalid_heart_rate("信号近似常数")

    nperseg = min(values.size, max(64, int(round(sample_rate * 8.0))))
    nfft = max(2048, 1 << int(np.ceil(np.log2(nperseg))))
    try:
        frequencies, power = signal.welch(
            values,
            fs=sample_rate,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            nfft=nfft,
            detrend="constant",
            scaling="density",
        )
    except (ValueError, FloatingPointError) as exc:
        return invalid_heart_rate(f"Welch 功率谱失败：{exc}")
    if frequencies.size == 0 or power.size == 0 or not np.all(np.isfinite(power)):
        return invalid_heart_rate("功率谱为空或包含非法数值")

    low_hz, high_hz = config.MIN_BPM / 60.0, config.MAX_BPM / 60.0
    band_mask = (frequencies >= low_hz) & (frequencies <= high_hz)
    if not np.any(band_mask):
        return invalid_heart_rate("目标心率频段为空")
    band_power = power[band_mask]
    if band_power.size == 0 or float(np.max(band_power)) <= 0:
        return invalid_heart_rate("目标频段没有有效能量")

    total_power = float(np.sum(power[frequencies > 0]))
    band_power_ratio = float(np.sum(band_power) / total_power) if total_power > 0 else 0.0
    if band_power_ratio < config.MIN_BAND_POWER_RATIO:
        return invalid_heart_rate("主能量不在目标心率频段")

    peak_index_in_band = int(np.argmax(band_power))
    band_frequencies = frequencies[band_mask]
    peak_frequency = float(band_frequencies[peak_index_in_band])
    peak_power = float(band_power[peak_index_in_band])
    bpm = peak_frequency * 60.0
    if (
        not np.isfinite(bpm)
        or bpm < config.MIN_BPM
        or bpm > config.MAX_BPM
    ):
        return invalid_heart_rate("估计心率超出合法范围")
    return HeartRateResult(
        bpm=bpm,
        peak_frequency_hz=peak_frequency,
        peak_power=peak_power,
        frequencies=frequencies,
        power_spectrum=power,
        valid=True,
        message="OK",
    )


class BPMSmoother:
    """保留最近合法 BPM，并使用中位数抑制跳变。"""

    def __init__(self, window_size: int = config.BPM_SMOOTH_WINDOW) -> None:
        self._values: deque[float] = deque(maxlen=window_size)

    @property
    def values(self) -> tuple[float, ...]:
        return tuple(self._values)

    def update(self, bpm: float | None) -> float | None:
        if bpm is None or not np.isfinite(bpm):
            return self.current()
        value = float(bpm)
        if not config.MIN_BPM <= value <= config.MAX_BPM:
            return self.current()
        if self._values:
            median = float(np.median(self._values))
            if abs(value - median) > config.BPM_MAX_JUMP:
                return median
        self._values.append(value)
        return self.current()

    def current(self) -> float | None:
        return float(np.median(self._values)) if self._values else None

    def clear(self) -> None:
        self._values.clear()


def evaluate_signal_quality(
    *,
    face_detected: bool,
    detection_score: float,
    face_size: tuple[float, float],
    valid_roi_count: int,
    mean_valid_pixel_ratio: float,
    duration: float,
    filtered_signal: np.ndarray | None,
    heart_rate: HeartRateResult,
    recent_bpms: tuple[float, ...],
) -> SignalQuality:
    """综合采集条件、频谱主峰和近期 BPM 稳定性。"""

    if not face_detected:
        return SignalQuality(0.0, "INVALID", "请正对摄像头")
    if face_size[0] < config.MIN_FACE_WIDTH or face_size[1] < config.MIN_FACE_HEIGHT:
        return SignalQuality(10.0, "INVALID", "脸部距离太远")
    if valid_roi_count < config.MIN_VALID_ROI_COUNT:
        return SignalQuality(15.0, "INVALID", "光线过暗或 ROI 无有效像素")
    if duration < config.MIN_MEASURE_SECONDS:
        progress = min(1.0, duration / config.MIN_MEASURE_SECONDS)
        return SignalQuality(20.0 + 25.0 * progress, "INVALID", "正在积累信号")
    if filtered_signal is None or not heart_rate.valid:
        return SignalQuality(25.0, "INVALID", heart_rate.message)

    score = 0.0
    score += 15.0 * float(np.clip(detection_score, 0.0, 1.0))
    score += 15.0 * min(1.0, min(face_size) / (2.0 * config.MIN_FACE_WIDTH))
    score += 15.0 * min(1.0, valid_roi_count / len(config.ROI_RATIOS))
    score += 15.0 * float(np.clip(mean_valid_pixel_ratio, 0.0, 1.0))
    score += 10.0 * min(1.0, duration / config.BUFFER_SECONDS)

    values = np.asarray(filtered_signal, dtype=np.float64)
    signal_std = float(np.std(values))
    score += 10.0 * min(1.0, signal_std / 0.002)

    frequencies = heart_rate.frequencies
    power = heart_rate.power_spectrum
    band = (frequencies >= config.MIN_BPM / 60.0) & (
        frequencies <= config.MAX_BPM / 60.0
    )
    band_power = power[band]
    if band_power.size > 2:
        background = float(np.median(band_power))
        peak_ratio = heart_rate.peak_power / max(background, np.finfo(float).eps)
    else:
        peak_ratio = 0.0
    score += 15.0 * min(1.0, peak_ratio / 10.0)

    if len(recent_bpms) >= 2:
        variability = float(np.std(recent_bpms))
        score += 5.0 * max(0.0, 1.0 - variability / 8.0)
    else:
        score += 2.0
    score = float(np.clip(score, 0.0, 100.0))
    if peak_ratio < config.MIN_PEAK_TO_BACKGROUND:
        return SignalQuality(min(score, 44.0), "POOR", "信号质量较差")
    if score >= 70.0:
        return SignalQuality(score, "GOOD", "信号稳定")
    if score >= 45.0:
        return SignalQuality(score, "FAIR", "请保持头部静止")
    return SignalQuality(score, "POOR", "信号质量较差")


class RPPGProcessor:
    """组织缓冲、预处理、BPM 估计及平滑。"""

    def __init__(self) -> None:
        self.buffer = RGBSignalBuffer()
        self.bpm_smoother = BPMSmoother()
        self.last_snapshot = AnalysisSnapshot()
        self.last_update_time = float("-inf")

    def append(
        self,
        timestamp: float,
        combined_rgb: np.ndarray,
        roi_samples: Mapping[str, ROIColorSample],
    ) -> bool:
        return self.buffer.append(timestamp, combined_rgb, roi_samples)

    def clear(self) -> None:
        self.buffer.clear()
        self.bpm_smoother.clear()
        self.last_snapshot = AnalysisSnapshot()
        self.last_update_time = float("-inf")

    def analyze(
        self,
        now: float,
        face: FaceResult | None,
        roi_samples: Mapping[str, ROIColorSample],
        force: bool = False,
    ) -> AnalysisSnapshot:
        """按更新间隔执行一次完整分析；任何单次失败均返回安全状态。"""

        if (
            not force
            and now - self.last_update_time < config.RESULT_UPDATE_INTERVAL
        ):
            return self.last_snapshot
        self.last_update_time = now
        timestamps, rgb = self.buffer.get_arrays()
        valid_samples = [sample for sample in roi_samples.values() if sample.valid]
        ratios = [sample.valid_ratio for sample in valid_samples]
        face_size = (
            (float(face.bbox[2] - face.bbox[0]), float(face.bbox[3] - face.bbox[1]))
            if face is not None
            else (0.0, 0.0)
        )

        if not self.buffer.is_ready():
            quality = evaluate_signal_quality(
                face_detected=face is not None,
                detection_score=face.score if face is not None else 0.0,
                face_size=face_size,
                valid_roi_count=len(valid_samples),
                mean_valid_pixel_ratio=float(np.mean(ratios)) if ratios else 0.0,
                duration=self.buffer.duration(),
                filtered_signal=None,
                heart_rate=invalid_heart_rate("正在积累信号"),
                recent_bpms=self.bpm_smoother.values,
            )
            self.last_snapshot = AnalysisSnapshot(
                timestamps=timestamps,
                quality=quality,
            )
            return self.last_snapshot

        try:
            raw_signal = extract_rppg(rgb)
        except (ValueError, NotImplementedError) as exc:
            self.last_snapshot = AnalysisSnapshot(
                timestamps=timestamps,
                quality=SignalQuality(0.0, "INVALID", str(exc)),
            )
            return self.last_snapshot

        uniform_times, uniform_signal, sample_rate = resample_uniform(
            timestamps, raw_signal
        )
        if sample_rate is None:
            self.last_snapshot = AnalysisSnapshot(
                timestamps=timestamps,
                raw_signal=raw_signal,
                quality=SignalQuality(20.0, "INVALID", "时间戳或实际帧率异常"),
            )
            return self.last_snapshot
        filtered, filter_message = bandpass_filter(uniform_signal, sample_rate)
        if filtered is None:
            heart_rate = invalid_heart_rate(filter_message)
        else:
            heart_rate = estimate_heart_rate(filtered, sample_rate)
        smoothed_bpm = (
            self.bpm_smoother.update(heart_rate.bpm) if heart_rate.valid else None
        )
        quality = evaluate_signal_quality(
            face_detected=face is not None,
            detection_score=face.score if face is not None else 0.0,
            face_size=face_size,
            valid_roi_count=len(valid_samples),
            mean_valid_pixel_ratio=float(np.mean(ratios)) if ratios else 0.0,
            duration=self.buffer.duration(),
            filtered_signal=filtered,
            heart_rate=heart_rate,
            recent_bpms=self.bpm_smoother.values,
        )
        if quality.level == "INVALID":
            smoothed_bpm = None
        self.last_snapshot = AnalysisSnapshot(
            timestamps=timestamps,
            raw_signal=raw_signal,
            uniform_times=uniform_times,
            filtered_signal=filtered if filtered is not None else np.empty(0),
            frequencies=heart_rate.frequencies,
            power_spectrum=heart_rate.power_spectrum,
            raw_bpm=heart_rate.bpm if heart_rate.valid else None,
            smoothed_bpm=smoothed_bpm,
            quality=quality,
            effective_fps=sample_rate,
        )
        return self.last_snapshot


CSV_COLUMNS = [
    "timestamp",
    "face_x1",
    "face_y1",
    "face_x2",
    "face_y2",
    "detection_score",
    "forehead_r",
    "forehead_g",
    "forehead_b",
    "forehead_valid_ratio",
    "left_cheek_r",
    "left_cheek_g",
    "left_cheek_b",
    "left_cheek_valid_ratio",
    "right_cheek_r",
    "right_cheek_g",
    "right_cheek_b",
    "right_cheek_valid_ratio",
    "combined_r",
    "combined_g",
    "combined_b",
    "raw_rppg",
    "filtered_rppg",
    "raw_bpm",
    "smoothed_bpm",
    "quality_score",
    "quality_level",
]


class SessionRecorder:
    """保存一次测量的逐帧数据，并安全导出 CSV。"""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    def clear(self) -> None:
        self.rows.clear()

    def append(
        self,
        timestamp: float,
        face: FaceResult,
        roi_samples: Mapping[str, ROIColorSample],
        combined_rgb: np.ndarray,
        snapshot: AnalysisSnapshot,
    ) -> None:
        row: dict[str, object] = {column: "" for column in CSV_COLUMNS}
        row.update(
            {
                "timestamp": f"{timestamp:.9f}",
                "face_x1": float(face.bbox[0]),
                "face_y1": float(face.bbox[1]),
                "face_x2": float(face.bbox[2]),
                "face_y2": float(face.bbox[3]),
                "detection_score": face.score,
                "combined_r": float(combined_rgb[0]),
                "combined_g": float(combined_rgb[1]),
                "combined_b": float(combined_rgb[2]),
                "raw_bpm": snapshot.raw_bpm if snapshot.raw_bpm is not None else "",
                "smoothed_bpm": (
                    snapshot.smoothed_bpm if snapshot.smoothed_bpm is not None else ""
                ),
                "quality_score": snapshot.quality.score,
                "quality_level": snapshot.quality.level,
            }
        )
        for name in config.ROI_RATIOS:
            sample = roi_samples.get(name, ROIColorSample(None, 0.0))
            row[f"{name}_valid_ratio"] = sample.valid_ratio
            if sample.rgb is not None:
                row[f"{name}_r"], row[f"{name}_g"], row[f"{name}_b"] = (
                    float(sample.rgb[0]),
                    float(sample.rgb[1]),
                    float(sample.rgb[2]),
                )
        self.rows.append(row)

    def apply_snapshot(self, snapshot: AnalysisSnapshot) -> None:
        """把当前窗口的 raw/filtered rPPG 回填到相应逐帧记录。"""

        if not self.rows or snapshot.timestamps.size == 0:
            return
        row_times = np.asarray([float(row["timestamp"]) for row in self.rows])
        start = float(snapshot.timestamps[0])
        end = float(snapshot.timestamps[-1])
        indices = np.flatnonzero((row_times >= start) & (row_times <= end))
        if snapshot.raw_signal.size == snapshot.timestamps.size:
            raw_values = np.interp(
                row_times[indices],
                snapshot.timestamps,
                snapshot.raw_signal,
            )
            for index, value in zip(indices, raw_values):
                self.rows[int(index)]["raw_rppg"] = float(value)
        if snapshot.filtered_signal.size and snapshot.uniform_times.size:
            target_times = row_times[indices]
            in_range = (target_times >= snapshot.uniform_times[0]) & (
                target_times <= snapshot.uniform_times[-1]
            )
            interpolated = np.interp(
                target_times[in_range],
                snapshot.uniform_times,
                snapshot.filtered_signal,
            )
            for index, value in zip(indices[in_range], interpolated):
                self.rows[int(index)]["filtered_rppg"] = float(value)

    def save(self, directory: Path | None = None) -> Path | None:
        """保存 CSV；没有数据时返回 ``None``。"""

        if not self.rows:
            return None
        output_directory = directory or config.output_path()
        output_directory.mkdir(parents=True, exist_ok=True)
        filename = f"rppg_{datetime.now():%Y%m%d_%H%M%S}.csv"
        path = output_directory / filename
        try:
            with path.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                writer.writerows(self.rows)
        except OSError as exc:
            raise RuntimeError(f"CSV 保存失败：{exc}") from exc
        return path
