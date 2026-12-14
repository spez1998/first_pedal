"""STFT-based top-component processing."""

from __future__ import annotations

import numpy as np

WINDOWS = ("hann", "hamming", "blackman", "rect")


def make_window(name: str, size: int) -> np.ndarray:
    """Periodic windows (the right flavour for STFT / overlap-add)."""
    n = np.arange(size)
    if name == "hann":
        return 0.5 - 0.5 * np.cos(2 * np.pi * n / size)
    if name == "hamming":
        return 0.54 - 0.46 * np.cos(2 * np.pi * n / size)
    if name == "blackman":
        return (0.42 - 0.5 * np.cos(2 * np.pi * n / size)
                + 0.08 * np.cos(4 * np.pi * n / size))
    if name == "rect":
        return np.ones(size)
    raise ValueError(f"Unknown window: {name}")


def apply_envelope(spectra: np.ndarray, envelope: np.ndarray,
                   enable_dc: bool) -> np.ndarray:
    """Keep the strongest len(envelope) bins per row, scaled by rank.

    The strongest bin in each row is scaled by envelope[0], the next by
    envelope[1], and so on. Every other bin is zeroed.
    """
    k = len(envelope)
    mag = np.abs(spectra)
    if not enable_dc:
        mag[:, 0] = -1.0  # never selected

    # Unordered top-k, then sort those k by magnitude, strongest first.
    idx = np.argpartition(mag, -k, axis=1)[:, -k:]
    order = np.argsort(-np.take_along_axis(mag, idx, axis=1), axis=1)
    idx = np.take_along_axis(idx, order, axis=1)

    kept = np.take_along_axis(spectra, idx, axis=1) * envelope
    out = np.zeros_like(spectra)
    np.put_along_axis(out, idx, kept, axis=1)
    return out


def process_channel(x: np.ndarray, win_size: int, hop: int,
                    window: np.ndarray, envelope: np.ndarray,
                    enable_dc: bool, batch_frames: int = 512) -> np.ndarray:
    n = len(x)

    # Pad both ends so every real sample gets the full overlap of frames.
    pad = win_size - hop
    n_frames = max(1, int(np.ceil((n + 2 * pad - win_size) / hop)) + 1)
    total = (n_frames - 1) * hop + win_size
    padded = np.zeros(total)
    padded[pad:pad + n] = x

    frames = np.lib.stride_tricks.sliding_window_view(padded, win_size)[::hop]
    frames = frames[:n_frames]

    out = np.zeros(total)
    wsum = np.zeros(total)
    w2 = window ** 2

    # Process in batches to keep memory use bounded on long files.
    for start in range(0, n_frames, batch_frames):
        batch = frames[start:start + batch_frames] * window       # analysis window
        spectra = np.fft.rfft(batch, axis=1)
        spectra = apply_envelope(spectra, envelope, enable_dc)
        rec = np.fft.irfft(spectra, n=win_size, axis=1) * window  # synthesis window

        for i in range(rec.shape[0]):
            pos = (start + i) * hop
            out[pos:pos + win_size] += rec[i]
            wsum[pos:pos + win_size] += w2

    nz = wsum > 1e-8
    out[nz] /= wsum[nz]
    return out[pad:pad + n]
