"""V6 high-pass energy VAD; filtering is applied only to detection."""

import numpy as np
from scipy.signal import butter, sosfilt


def detect_speech(
    audio,
    sample_rate=16000,
    cutoff_hz=150.0,
    frame_ms=20,
    noise_percentile=20,
    noise_multiplier=3.0,
    min_threshold=0.001,
    min_active_ms=60,
):
    """Detect sustained energy and return diagnostics without modifying audio."""
    audio = np.asarray(audio, dtype=np.float32)
    frame_size = int(round(sample_rate * frame_ms / 1000))
    if frame_size <= 0:
        raise ValueError("frame_ms must produce at least one sample")
    if cutoff_hz < 0 or cutoff_hz >= sample_rate / 2:
        raise ValueError("cutoff_hz must be in [0, sample_rate / 2)")
    if cutoff_hz > 0:
        sos = butter(4, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
        vad_audio = sosfilt(sos, audio.astype(np.float64))
    else:
        vad_audio = audio.astype(np.float64)
    num_frames = len(audio) // frame_size
    if num_frames == 0:
        return {
            "detected": False,
            "start_sample": None,
            "start_ms": None,
            "noise_floor": 0.0,
            "threshold": float(min_threshold),
            "max_rms": 0.0,
        }
    frames = vad_audio[:num_frames * frame_size].reshape(num_frames, frame_size)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    noise_floor = float(np.percentile(rms, noise_percentile))
    threshold = float(max(min_threshold, noise_floor * noise_multiplier))
    active = rms > threshold
    min_active_frames = max(1, int(np.ceil(min_active_ms / frame_ms)))
    start_frame = next(
        (
            i for i in range(len(active) - min_active_frames + 1)
            if np.all(active[i:i + min_active_frames])
        ),
        None,
    )
    return {
        "detected": start_frame is not None,
        "start_sample": None if start_frame is None else int(start_frame * frame_size),
        "start_ms": None if start_frame is None else int(start_frame * frame_ms),
        "noise_floor": noise_floor,
        "threshold": threshold,
        "max_rms": float(np.max(rms)),
    }


def align_speech(
    audio,
    sample_rate=16000,
    cutoff_hz=150.0,
    pre_roll_ms=150,
    target_start_ms=200,
    **vad_kwargs,
):
    """Align detected speech; the high-pass filter affects detection only.

    target_start_ms is the insertion point of the pre-roll segment, not
    necessarily the detected speech onset.
    """
    audio = np.asarray(audio, dtype=np.float32)
    detection = detect_speech(
        audio, sample_rate=sample_rate, cutoff_hz=cutoff_hz, **vad_kwargs
    )
    if not detection["detected"]:
        return audio.copy()
    pre_roll = int(sample_rate * pre_roll_ms / 1000)
    target_start = int(sample_rate * target_start_ms / 1000)
    source_start = max(0, detection["start_sample"] - pre_roll)
    aligned = np.zeros_like(audio)
    copy_length = min(len(audio) - source_start, len(audio) - target_start)
    if copy_length > 0:
        aligned[target_start:target_start + copy_length] = audio[
            source_start:source_start + copy_length
        ]
    return aligned
