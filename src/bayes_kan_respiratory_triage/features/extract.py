from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fftpack import dct
from scipy.signal import stft


@dataclass(slots=True)
class FeatureSpec:
    sample_rate: int = 8000
    n_fft: int = 512
    win_length: int = 200
    hop_length: int = 80
    n_mels: int = 128
    n_mfcc: int = 40
    n_chroma: int = 12
    target_frames: int = 500


def _fix_frames(feature_map: np.ndarray, target_frames: int) -> np.ndarray:
    frames = feature_map.shape[-1]
    if frames == target_frames:
        return feature_map.astype(np.float32, copy=False)
    if frames > target_frames:
        return feature_map[..., :target_frames].astype(np.float32, copy=False)
    padded = np.zeros((*feature_map.shape[:-1], target_frames), dtype=np.float32)
    padded[..., :frames] = feature_map
    return padded


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(
    *,
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    upper = fmax if fmax is not None else sample_rate / 2.0
    mel_points = np.linspace(_hz_to_mel(np.array([fmin]))[0], _hz_to_mel(np.array([upper]))[0], n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    filterbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for mel_index in range(1, n_mels + 1):
        left = bins[mel_index - 1]
        center = bins[mel_index]
        right = bins[mel_index + 1]

        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1

        for freq_bin in range(left, min(center, filterbank.shape[1])):
            filterbank[mel_index - 1, freq_bin] = (freq_bin - left) / max(center - left, 1)
        for freq_bin in range(center, min(right, filterbank.shape[1])):
            filterbank[mel_index - 1, freq_bin] = (right - freq_bin) / max(right - center, 1)

    return filterbank


def _compute_stft_power(waveform: np.ndarray, spec: FeatureSpec) -> tuple[np.ndarray, np.ndarray]:
    frequencies, _, stft_matrix = stft(
        waveform,
        fs=spec.sample_rate,
        window="hann",
        nperseg=spec.win_length,
        noverlap=spec.win_length - spec.hop_length,
        nfft=spec.n_fft,
        boundary=None,
        padded=False,
    )
    power = np.abs(stft_matrix) ** 2
    return frequencies.astype(np.float32), power.astype(np.float32)


def _power_to_db(power: np.ndarray, amin: float = 1e-10) -> np.ndarray:
    reference = max(float(np.max(power)), amin)
    return 10.0 * np.log10(np.maximum(power, amin) / reference)


def _compute_log_mel(power: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    mel_basis = _mel_filterbank(
        sample_rate=spec.sample_rate,
        n_fft=spec.n_fft,
        n_mels=spec.n_mels,
    )
    mel_power = mel_basis @ power
    return _power_to_db(mel_power)


def _compute_mfcc(log_mel: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    coeffs = dct(log_mel, type=2, axis=0, norm="ortho")
    return coeffs[: spec.n_mfcc].astype(np.float32, copy=False)


def _compute_chroma(frequencies: np.ndarray, power: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    chroma = np.zeros((spec.n_chroma, power.shape[1]), dtype=np.float32)
    valid = frequencies > 0
    freq_values = frequencies[valid]
    if freq_values.size == 0:
        return chroma

    midi = 69.0 + 12.0 * np.log2(freq_values / 440.0)
    chroma_bins = np.mod(np.round(midi).astype(int), spec.n_chroma)
    power_valid = power[valid]

    for row_index, chroma_bin in enumerate(chroma_bins):
        chroma[chroma_bin] += power_valid[row_index]

    normalizer = np.maximum(chroma.sum(axis=0, keepdims=True), 1e-8)
    return chroma / normalizer


def extract_feature_triplet(
    waveform: np.ndarray,
    spec: FeatureSpec,
) -> dict[str, np.ndarray]:
    frequencies, power = _compute_stft_power(waveform, spec)
    log_mel = _compute_log_mel(power, spec)
    mfcc = _compute_mfcc(log_mel, spec)
    chroma = _compute_chroma(frequencies, power, spec)

    return {
        "mel": _fix_frames(log_mel, spec.target_frames),
        "mfcc": _fix_frames(mfcc, spec.target_frames),
        "chroma": _fix_frames(chroma, spec.target_frames),
    }
