"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import Config, ConfigError, default_config_path, load_config
from .dsp import make_window, process_channel


def process_file(path: Path, out_path: Path, cfg: Config) -> None:
    info = sf.info(path)
    data, sr = sf.read(path, dtype="float64", always_2d=True)

    hop = cfg.hop
    window = make_window(cfg.window_fcn, cfg.window_size)

    print(f"{path.name}: {sr} Hz, {data.shape[1]} ch, {len(data)} samples | "
          f"window={cfg.window_size} ({cfg.window_fcn}), hop={hop}, "
          f"bin width={sr / cfg.window_size:.2f} Hz")

    result = np.column_stack([
        process_channel(data[:, ch], cfg.window_size, hop, window,
                        cfg.envelope, cfg.enable_dc)
        for ch in range(data.shape[1])
    ])

    peak = np.max(np.abs(result))
    if peak > 1.0:
        print(f"  note: peak {peak:.2f} exceeds full scale; clipping")
    result = np.clip(result, -1.0, 1.0)

    # Keep the original sample format (e.g. PCM_16) where possible.
    sf.write(out_path, result, sr, subtype=info.subtype)
    print(f"  wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Keep only the strongest FFT components per window of a "
                    "WAV file, weighted by a per-rank envelope. All processing "
                    "settings come from a TOML config file.")
    p.add_argument("inputs", nargs="*", type=Path, help="Input WAV file(s)")
    p.add_argument("-o", "--output", type=Path,
                   help="Output path (only valid with a single input). "
                        "Default: <input>_top.wav")
    p.add_argument("-c", "--config", type=Path,
                   help="Path to a TOML config file "
                        "(default: the config.toml bundled with the package)")
    p.add_argument("--show-config-path", action="store_true",
                   help="Print the path of the default config file and exit")
    args = p.parse_args()

    if args.show_config_path:
        print(default_config_path())
        return
    if not args.inputs:
        p.error("at least one input WAV file is required")
    if args.output and len(args.inputs) > 1:
        p.error("--output can only be used with a single input file")

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        sys.exit(f"error: {e}")

    for path in args.inputs:
        out_path = args.output or path.with_name(f"{path.stem}_top.wav")
        process_file(path, out_path, cfg)


if __name__ == "__main__":
    main()
