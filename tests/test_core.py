"""不依赖摄像头和模型文件的核心单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

import config
from face_detector import (
    FaceResult,
    FaceSmoother,
    ROIColorSample,
    clip_bbox,
    extract_roi_rgb,
    generate_rois,
    xyxy_to_xywh,
)
from rppg_processor import (
    AnalysisSnapshot,
    BPMSmoother,
    RGBSignalBuffer,
    SessionRecorder,
    SignalQuality,
    bandpass_filter,
    estimate_heart_rate,
    extract_rppg,
    resample_uniform,
)


def test_xyxy_format_and_conversion() -> None:
    bbox = np.array([10.0, 20.0, 110.0, 220.0])
    np.testing.assert_allclose(xyxy_to_xywh(bbox), [10.0, 20.0, 100.0, 200.0])


def test_bbox_clipping_stays_inside_image() -> None:
    clipped = clip_bbox(np.array([-10, -20, 120, 90]), (80, 100, 3))
    np.testing.assert_allclose(clipped, [0, 0, 100, 80])


@pytest.mark.parametrize(
    "bbox",
    [
        np.array([10, 10, 10, 20]),
        np.array([20, 10, 10, 20]),
        np.array([np.nan, 0, 20, 20]),
    ],
)
def test_invalid_bbox_returns_none(bbox: np.ndarray) -> None:
    assert clip_bbox(bbox, (100, 100, 3)) is None


def test_rois_stay_inside_image() -> None:
    rois = generate_rois(np.array([-20, -10, 120, 110]), (100, 100, 3))
    assert set(rois) == {"forehead", "left_cheek", "right_cheek"}
    for x1, y1, x2, y2 in rois.values():
        assert 0 <= x1 < x2 <= 100
        assert 0 <= y1 < y2 <= 100


def test_invalid_face_bbox_yields_no_rois() -> None:
    assert generate_rois(np.array([5, 5, 5, 20]), (100, 100, 3)) == {}


def test_empty_roi_is_safe() -> None:
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    sample = extract_roi_rgb(frame, (10, 10, 10, 15))
    assert sample.rgb is None
    assert sample.valid_ratio == 0.0


def make_face(offset: float = 0.0) -> FaceResult:
    return FaceResult(
        bbox=np.array([0.0, 0.0, 100.0, 100.0]) + offset,
        keypoints=np.full((5, 2), 20.0 + offset),
        score=0.9,
    )


def test_smoother_first_input_and_continuous_update() -> None:
    smoother = FaceSmoother(bbox_alpha=0.2, keypoint_alpha=0.2)
    first = smoother.update(make_face())
    np.testing.assert_allclose(first.bbox, [0, 0, 100, 100])
    second = smoother.update(make_face(10.0))
    np.testing.assert_allclose(second.bbox, [2, 2, 102, 102])
    np.testing.assert_allclose(second.keypoints, np.full((5, 2), 22.0))


def test_smoother_reset() -> None:
    smoother = FaceSmoother()
    smoother.update(make_face())
    smoother.reset()
    assert smoother.current is None


def test_smoother_rejects_bad_shape() -> None:
    smoother = FaceSmoother()
    with pytest.raises(ValueError, match="shape"):
        smoother.update(
            FaceResult(np.zeros(4), np.zeros((4, 2)), 0.9)
        )


def test_bgr_to_rgb_and_valid_ratio() -> None:
    frame = np.full((10, 10, 3), (60, 100, 180), dtype=np.uint8)
    sample = extract_roi_rgb(frame, (0, 0, 10, 10))
    assert sample.valid_ratio == pytest.approx(1.0)
    np.testing.assert_allclose(sample.rgb, [180, 100, 60])


def test_no_valid_pixels_returns_none() -> None:
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    sample = extract_roi_rgb(frame, (0, 0, 10, 10))
    assert sample.rgb is None
    assert sample.valid_ratio == pytest.approx(0.0)


def test_resample_nonuniform_timestamps_and_rate() -> None:
    rng = np.random.default_rng(7)
    deltas = np.clip(1.0 / 30.0 + rng.normal(0, 0.001, 360), 0.02, 0.05)
    times = np.cumsum(deltas)
    values = np.sin(2 * np.pi * 1.2 * times)
    uniform_times, uniform_values, fps = resample_uniform(times, values)
    assert uniform_times.size == uniform_values.size
    assert np.all(np.diff(uniform_times) > 0)
    assert fps == pytest.approx(30.0, rel=0.08)


def test_resample_duplicate_and_reversed_timestamps() -> None:
    times = np.arange(0.0, 2.0, 1.0 / 30.0)
    duplicate_times = np.concatenate([times[::-1], [times[10]]])
    values = np.sin(duplicate_times)
    uniform_times, uniform_values, fps = resample_uniform(
        duplicate_times, values
    )
    assert uniform_times.size == uniform_values.size
    assert uniform_times.size >= config.MIN_SIGNAL_SAMPLES
    assert fps == pytest.approx(30.0, rel=0.02)


def test_resample_too_short_is_safe() -> None:
    times, values, fps = resample_uniform(np.array([0.0, 0.1]), np.ones(2))
    assert times.size == 0
    assert values.size == 0
    assert fps is None


def test_bandpass_preserves_length_without_nan() -> None:
    times = np.arange(0.0, 12.0, 1.0 / 30.0)
    values = np.sin(2 * np.pi * 1.2 * times) + 0.2 * times
    filtered, message = bandpass_filter(values, 30.0)
    assert message == "OK"
    assert filtered is not None
    assert filtered.shape == values.shape
    assert np.all(np.isfinite(filtered))


def test_bandpass_short_input_is_safe() -> None:
    filtered, message = bandpass_filter(np.ones(5), 30.0)
    assert filtered is None
    assert "过短" in message


def synthetic_rgb_signal(frequency_hz: float = 1.2) -> tuple[np.ndarray, np.ndarray]:
    times = np.arange(0.0, 12.0, 1.0 / 30.0)
    rgb = np.column_stack(
        [
            np.full(times.size, 100.0),
            120.0 + 2.0 * np.sin(2 * np.pi * frequency_hz * times),
            np.full(times.size, 90.0),
        ]
    )
    return times, rgb


def test_green_welch_estimates_72_bpm() -> None:
    times, rgb = synthetic_rgb_signal()
    raw = extract_rppg(rgb)
    uniform_times, uniform_signal, fps = resample_uniform(times, raw)
    assert uniform_times.size > 0 and fps is not None
    filtered, message = bandpass_filter(uniform_signal, fps)
    assert filtered is not None, message
    result = estimate_heart_rate(filtered, fps)
    assert result.valid
    assert result.bpm == pytest.approx(72.0, abs=3.0)


@pytest.mark.parametrize(
    "values",
    [
        np.empty(0),
        np.ones(360),
        np.full(360, np.nan),
    ],
)
def test_invalid_signals_do_not_produce_bpm(values: np.ndarray) -> None:
    result = estimate_heart_rate(values, 30.0)
    assert not result.valid
    assert result.bpm is None


def test_out_of_band_signal_does_not_produce_bpm() -> None:
    times = np.arange(0.0, 12.0, 1.0 / 30.0)
    values = np.sin(2 * np.pi * 4.0 * times)
    result = estimate_heart_rate(values, 30.0)
    assert not result.valid
    assert result.bpm is None


def test_buffer_uses_elapsed_time_and_clear() -> None:
    buffer = RGBSignalBuffer(max_seconds=1.0)
    for index in range(60):
        assert buffer.append(index / 30.0, np.ones(3))
    timestamps, rgb = buffer.get_arrays()
    assert timestamps[-1] - timestamps[0] <= 1.0 + 1e-9
    assert rgb.shape[1] == 3
    buffer.clear()
    assert buffer.duration() == 0.0
    assert buffer.get_arrays()[1].shape == (0, 3)


def test_bpm_smoother_median_and_jump_rejection() -> None:
    smoother = BPMSmoother()
    assert smoother.update(70.0) == 70.0
    assert smoother.update(72.0) == 71.0
    assert smoother.update(150.0) == 71.0
    smoother.clear()
    assert smoother.current() is None


def test_saving_without_data_is_safe(tmp_path) -> None:
    recorder = SessionRecorder()
    assert recorder.save(tmp_path) is None


def test_csv_contains_required_measurement_columns(tmp_path) -> None:
    recorder = SessionRecorder()
    samples = {
        name: ROIColorSample(np.array([120.0, 110.0, 100.0]), 0.8)
        for name in config.ROI_RATIOS
    }
    snapshot = AnalysisSnapshot(
        timestamps=np.array([1.0]),
        raw_signal=np.array([0.01]),
        uniform_times=np.array([1.0]),
        filtered_signal=np.array([0.005]),
        raw_bpm=72.0,
        smoothed_bpm=72.0,
        quality=SignalQuality(80.0, "GOOD", "信号稳定"),
    )
    recorder.append(1.0, make_face(), samples, np.array([120, 110, 100]), snapshot)
    recorder.apply_snapshot(snapshot)
    path = recorder.save(tmp_path)
    assert path is not None
    content = path.read_text(encoding="utf-8-sig")
    assert "forehead_valid_ratio" in content
    assert "raw_rppg" in content
    assert "filtered_rppg" in content
    assert "72.0" in content
