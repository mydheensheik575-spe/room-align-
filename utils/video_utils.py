"""
RoomAlign AI - Video Processing Engine
Extracts keyframes from room videos, evaluates sharpness via Laplacian variance,
and returns RGB frames with frame metadata for user selection.
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class ExtractedFrame:
    """Single sampled video frame with sharpness and timing metadata."""
    frame_index: int
    timestamp_sec: float
    sharpness: float
    is_blurry: bool
    frame_rgb: np.ndarray


def is_frame_blurry(frame: np.ndarray, threshold: float = 60.0, input_is_bgr: bool = True) -> Tuple[bool, float]:
    """
    Evaluates frame sharpness using the variance of the Laplacian.
    Higher score = sharper image; lower score = motion blur.
    """
    if cv2 is None or frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return True, 0.0

    if frame.ndim == 2:
        gray = frame
    elif frame.shape[2] == 4:
        code = cv2.COLOR_BGRA2GRAY if input_is_bgr else cv2.COLOR_RGBA2GRAY
        gray = cv2.cvtColor(frame, code)
    else:
        code = cv2.COLOR_BGR2GRAY if input_is_bgr else cv2.COLOR_RGB2GRAY
        gray = cv2.cvtColor(frame, code)

    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return (variance < threshold), variance


def extract_video_frames(video_path: str,
                         sample_rate: int = 10,
                         max_frames: int = 12,
                         blur_threshold: float = 60.0) -> Tuple[List[ExtractedFrame], str]:
    """
    Samples frames from a room video, converts them to RGB, and ranks sharpest frames first.

    Returns:
        (frames, status_message)
        Never fabricates sharpness values; frames are flagged `is_blurry` honestly.
    """
    if cv2 is None:
        return [], "OpenCV is not available to read video files."
    if not video_path or sample_rate <= 0 or max_frames <= 0:
        return [], "Invalid video path or sampling settings."

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], "Could not open video file. Please upload a valid MP4, MOV, or AVI video."

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        fps = 30.0  # used only for approximate timestamp display

    sharp_frames: List[ExtractedFrame] = []
    blurry_frames: List[ExtractedFrame] = []
    frame_idx = 0

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if frame_idx % sample_rate == 0:
            is_blur, sharpness = is_frame_blurry(frame_bgr, blur_threshold, input_is_bgr=True)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            entry = ExtractedFrame(
                frame_index=frame_idx,
                timestamp_sec=round(frame_idx / fps, 2),
                sharpness=round(sharpness, 1),
                is_blurry=is_blur,
                frame_rgb=frame_rgb
            )
            if is_blur:
                blurry_frames.append(entry)
            else:
                sharp_frames.append(entry)

        frame_idx += 1

    cap.release()

    if frame_idx == 0:
        return [], "Video contains no readable frames. Please upload a different video or room photos."

    if sharp_frames:
        sharp_frames.sort(key=lambda f: f.sharpness, reverse=True)
        selected = sharp_frames[:max_frames]
        # Keep chronological order for easier manual selection
        selected.sort(key=lambda f: f.frame_index)
        msg = (
            f"Extracted {len(selected)} sharp frame(s) from {frame_idx} total video frames "
            f"(filtered out {len(blurry_frames)} blurry frame(s), threshold={blur_threshold:.0f})."
        )
        return selected, msg

    # No frame met the sharpness threshold: return real blurry frames with an honest warning
    blurry_frames.sort(key=lambda f: f.sharpness, reverse=True)
    selected = blurry_frames[:max_frames]
    selected.sort(key=lambda f: f.frame_index)
    if not selected:
        return [], "Insufficient valid frames could be sampled from this video."

    msg = (
        f"Warning: None of the sampled frames exceeded the sharpness threshold ({blur_threshold:.0f}). "
        f"Showing the {len(selected)} sharpest available frame(s) for manual inspection — "
        "consider uploading a steadier video or still photographs."
    )
    return selected, msg


def process_room_video(video_path: str,
                       sample_rate: int = 10,
                       max_frames: int = 12,
                       blur_threshold: float = 60.0) -> List[np.ndarray]:
    """
    Backwards-compatible wrapper returning extracted RGB frames.
    """
    frames, _ = extract_video_frames(
        video_path,
        sample_rate=sample_rate,
        max_frames=max_frames,
        blur_threshold=blur_threshold
    )
    return [f.frame_rgb for f in frames]
