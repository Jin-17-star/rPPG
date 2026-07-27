"""实时 rPPG 心率测量程序入口。"""

from __future__ import annotations

import sys
import time
from enum import Enum

import cv2
import numpy as np

import config
from display import draw_interface
from face_detector import (
    FaceDetector,
    FaceResult,
    FaceSmoother,
    extract_roi_samples,
    generate_rois,
)
from rppg_processor import (
    AnalysisSnapshot,
    RPPGProcessor,
    SessionRecorder,
    SignalQuality,
)


class AppState(Enum):
    SEARCHING = "SEARCHING"
    READY = "READY"
    MEASURING = "MEASURING"
    VALID = "VALID"
    INVALID = "INVALID"


class CameraManager:
    """管理 Windows 摄像头打开、参数设置与切换。"""

    def __init__(self, index: int = config.CAMERA_INDEX) -> None:
        self.index = index
        self.capture = self._open(index)
        if self.capture is None:
            raise RuntimeError(
                f"无法打开摄像头 {index}。请检查设备是否连接或被其他程序占用。"
            )

    @staticmethod
    def _open(index: int) -> cv2.VideoCapture | None:
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        capture = cv2.VideoCapture(index, backend)
        if not capture.isOpened():
            capture.release()
            return None
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        capture.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        return capture

    def switch(self) -> bool:
        """释放旧设备，并在有限编号内寻找下一台可用摄像头。"""

        old_index = self.index
        self.release()
        for offset in range(1, config.CAMERA_SWITCH_LIMIT):
            candidate_index = (old_index + offset) % config.CAMERA_SWITCH_LIMIT
            candidate = self._open(candidate_index)
            if candidate is not None:
                self.capture = candidate
                self.index = candidate_index
                return True
        self.capture = self._open(old_index)
        self.index = old_index
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.capture is None:
            return False, None
        ok, frame = self.capture.read()
        return bool(ok), frame if ok else None

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None


def reset_measurement(
    processor: RPPGProcessor,
    recorder: SessionRecorder,
) -> AnalysisSnapshot:
    processor.clear()
    recorder.clear()
    return processor.last_snapshot


def state_from_snapshot(
    measuring: bool,
    face: FaceResult | None,
    has_valid_rgb: bool,
    snapshot: AnalysisSnapshot,
) -> AppState:
    """依据人脸、采集阶段和质量生成唯一应用状态。"""

    if face is None:
        return AppState.SEARCHING
    if not measuring:
        return AppState.READY if has_valid_rgb else AppState.SEARCHING
    if (
        not snapshot.timestamps.size
        or snapshot.timestamps[-1] - snapshot.timestamps[0]
        < config.MIN_MEASURE_SECONDS
    ):
        return AppState.MEASURING
    if snapshot.quality.level in {"GOOD", "FAIR"} and snapshot.smoothed_bpm is not None:
        return AppState.VALID
    return AppState.INVALID


def main() -> int:
    """初始化资源并运行实时采集循环。"""

    print("正在初始化 SCRFD（首次运行可能下载 buffalo_l 模型）...")
    try:
        detector = FaceDetector()
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    print("SCRFD 初始化完成，使用 CPUExecutionProvider。")

    try:
        camera = CameraManager()
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    smoother = FaceSmoother()
    processor = RPPGProcessor()
    recorder = SessionRecorder()
    snapshot = processor.last_snapshot
    state = AppState.SEARCHING
    measuring = False
    show_signal_panel = config.SHOW_SIGNAL_PANEL_DEFAULT
    frame_index = 0
    last_frame_time = time.perf_counter()
    display_fps = 0.0
    status_message = f"Camera {camera.index}"
    failed_reads = 0

    try:
        while True:
            ok, frame = camera.read()
            now = time.perf_counter()
            if not ok or frame is None:
                failed_reads += 1
                if failed_reads >= config.CAMERA_FPS:
                    print("错误：摄像头连续读取失败。", file=sys.stderr)
                    break
                continue
            failed_reads = 0
            frame_delta = now - last_frame_time
            last_frame_time = now
            instant_fps = 1.0 / frame_delta if frame_delta > 0 else 0.0
            display_fps = (
                instant_fps
                if display_fps <= 0
                else 0.1 * instant_fps + 0.9 * display_fps
            )

            detection_due = frame_index % config.DETECTION_INTERVAL == 0
            if detection_due:
                detected = detector.detect(frame)
                if detected is not None:
                    face = smoother.update(detected)
                else:
                    cleared = False
                    for _ in range(config.DETECTION_INTERVAL):
                        cleared = smoother.mark_missing() or cleared
                    face = smoother.current
                    if cleared:
                        processor.clear()
                        snapshot = processor.last_snapshot
                        measuring = False
                        status_message = "Face lost; measurement reset"
            else:
                face = smoother.current

            rois = (
                generate_rois(face.bbox, frame.shape, face.keypoints)
                if face is not None
                else {}
            )
            roi_samples, combined_rgb = extract_roi_samples(frame, rois)
            has_valid_rgb = combined_rgb is not None

            if measuring and face is not None and combined_rgb is not None:
                if processor.append(now, combined_rgb, roi_samples):
                    snapshot = processor.analyze(now, face, roi_samples)
                    recorder.append(now, face, roi_samples, combined_rgb, snapshot)
                    recorder.apply_snapshot(snapshot)
            elif face is None:
                snapshot.quality = SignalQuality(0.0, "INVALID", "请正对摄像头")
                snapshot.smoothed_bpm = None
            elif combined_rgb is None:
                snapshot.quality = SignalQuality(
                    15.0, "INVALID", "光线过暗或 ROI 无有效像素"
                )
                snapshot.smoothed_bpm = None

            state = state_from_snapshot(
                measuring, face, has_valid_rgb, snapshot
            )
            canvas = draw_interface(
                frame,
                face=face,
                rois=rois,
                fps=display_fps,
                state=state.value,
                duration=processor.buffer.duration(),
                snapshot=snapshot,
                show_signal_panel=show_signal_panel,
                status_message=status_message,
            )
            cv2.imshow(config.WINDOW_NAME, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key != 255:
                character = chr(key).lower()
                if character == "s":
                    snapshot = reset_measurement(processor, recorder)
                    measuring = True
                    status_message = "Measurement started"
                elif character == "d":
                    show_signal_panel = not show_signal_panel
                elif character == "f":
                    try:
                        saved_path = recorder.save()
                        status_message = (
                            f"Saved {saved_path.name}"
                            if saved_path is not None
                            else "No data to save"
                        )
                    except RuntimeError as exc:
                        status_message = str(exc)
                elif character == "r":
                    snapshot = reset_measurement(processor, recorder)
                    measuring = False
                    state = AppState.READY if face is not None else AppState.SEARCHING
                    status_message = "Reset"
                elif character == "c":
                    switched = camera.switch()
                    smoother.reset()
                    snapshot = reset_measurement(processor, recorder)
                    measuring = False
                    status_message = (
                        f"Camera {camera.index}"
                        if switched
                        else f"No other camera; using {camera.index}"
                    )
            frame_index += 1
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
