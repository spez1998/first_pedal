#!/usr/bin/env python3
"""
Reduce a WAV file to only the strongest N FFT components per window.

For each windowed frame of the audio:
  1. Apply an analysis window (Hann by default)
  2. Real FFT (rfft)
  3. Keep only the N bins with the largest magnitude, zero the rest
  4. Inverse real FFT (irfft)
  5. Apply a synthesis window and overlap-add into the output

The output is normalised by the accumulated window^2 sum, so any overlap
ratio reconstructs with correct gain.

Requires: numpy, soundfile   (pip install numpy soundfile)

Examples:
  python top_fft_components.py input.wav
  python top_fft_components.py input.wav -o out.wav --window-size 4096 --overlap 0.75
  python top_fft_components.py *.wav --top-n 5 --skip-dc
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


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


def keep_top_n(spectra: np.ndarray, top_n: int, skip_dc: bool) -> np.ndarray:
    """Zero everything except the top_n largest-magnitude bins in each row."""
    mag = np.abs(spectra)
    if skip_dc:
        mag[:, 0] = -1.0  # never selected
    idx = np.argpartition(mag, -top_n, axis=1)[:, -top_n:]
    mask = np.zeros(spectra.shape, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=1)
    return np.where(mask, spectra, 0)


def process_channel(x, win_size, hop, window, top_n, skip_dc, batch_frames=512):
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
        batch = frames[start:start + batch_frames] * window
        spectra = np.fft.rfft(batch, axis=1)
        spectra = keep_top_n(spectra, top_n, skip_dc)
        rec = np.fft.irfft(spectra, n=win_size, axis=1) * window

        for i in range(rec.shape[0]):
            pos = (start + i) * hop
            out[pos:pos + win_size] += rec[i]
            wsum[pos:pos + win_size] += w2

    nz = wsum > 1e-8
    out[nz] /= wsum[nz]
    return out[pad:pad + n]


def process_file(path: Path, out_path: Path, args) -> None:
    info = sf.info(path)
    data, sr = sf.read(path, dtype="float64", always_2d=True)

    hop = max(1, int(round(args.window_size * (1.0 - args.overlap))))
    window = make_window(args.window, args.window_size)

    print(f"{path.name}: {sr} Hz, {data.shape[1]} ch, {len(data)} samples | "
          f"window={args.window_size}, hop={hop}, "
          f"bin width={sr / args.window_size:.2f} Hz")

    result = np.column_stack([
        process_channel(data[:, ch], args.window_size, hop, window,
                        args.top_n, args.skip_dc)
        for ch in range(data.shape[1])
    ])

    peak = np.max(np.abs(result))
    if peak > 1.0:
        print(f"  note: peak {peak:.2f} exceeds full scale; clipping")
    result = np.clip(result, -1.0, 1.0)

    # Keep the original sample format (e.g. PCM_16) where possible.
    sf.write(out_path, result, sr, subtype=info.subtype)
    print(f"  wrote {out_path}")


def main():
    p = argparse.ArgumentParser(
        description="Keep only the top N FFT components per window of a WAV file.")
    p.add_argument("inputs", nargs="+", type=Path, help="Input WAV file(s)")
    p.add_argument("-o", "--output", type=Path,
                   help="Output path (only valid with a single input). "
                        "Default: <input>_top<N>.wav")
    p.add_argument("-w", "--window-size", type=int, default=2048,
                   help="FFT window size in samples (default: 2048)")
    p.add_argument("-v", "--overlap", type=float, default=0.5,
                   help="Window overlap as a fraction, 0 <= x < 1 (default: 0.5)")
    p.add_argument("-n", "--top-n", type=int, default=3,
                   help="Number of FFT bins to keep per window (default: 3)")
    p.add_argument("--window", choices=["hann", "hamming", "blackman", "rect"],
                   default="hann", help="Window function (default: hann)")
    p.add_argument("--skip-dc", action="store_true",
                   help="Never select the DC (0 Hz) bin")
    args = p.parse_args()

    if args.window_size < 2:
        p.error("--window-size must be at least 2")
    if not 0.0 <= args.overlap < 1.0:
        p.error("--overlap must be >= 0 and < 1")
    if not 1 <= args.top_n <= args.window_size // 2 + 1:
        p.error(f"--top-n must be between 1 and {args.window_size // 2 + 1}")
    if args.output and len(args.inputs) > 1:
        p.error("--output can only be used with a single input file")

    for path in args.inputs:
        out_path = args.output or path.with_name(f"{path.stem}_top{args.top_n}.wav")
        process_file(path, out_path, args)


if __name__ == "__main__":
    main()
