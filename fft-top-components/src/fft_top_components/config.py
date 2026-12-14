"""Loading and validation of the TOML configuration."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from .dsp import WINDOWS

# Rank names in order of strength; the length of this tuple is the number of
# components kept per window.
ENVELOPE_KEYS = ("first", "second", "third", "fourth",
                 "fifth", "sixth", "seventh", "eighth")

MIN_WINDOW_SIZE = 16  # needs at least 8 usable bins (+1 if DC is excluded)


class ConfigError(ValueError):
    """Raised when the configuration file is missing or invalid."""


@dataclass(frozen=True)
class Config:
    enable_dc: bool
    window_size: int
    overlap: float
    window_fcn: str          # normalised to lower case
    envelope: np.ndarray     # shape (8,), strongest component first

    @property
    def hop(self) -> int:
        return max(1, int(round(self.window_size * (1.0 - self.overlap))))


def default_config_path() -> Path:
    """The config.toml bundled inside the package."""
    return Path(str(resources.files("fft_top_components") / "config.toml"))


def load_config(path: Path | None = None) -> Config:
    path = path or default_config_path()
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from None

    try:
        general = raw["config"]["general"]
        envelope = raw["config"]["envelope"]
    except KeyError as e:
        raise ConfigError(
            f"{path}: missing section or key {e} "
            "(expected [config.general] and [config.envelope])") from None

    def get(table: dict, key: str, section: str):
        if key not in table:
            raise ConfigError(f"{path}: missing '{key}' in [config.{section}]")
        return table[key]

    enable_dc = get(general, "enable_dc", "general")
    if not isinstance(enable_dc, bool):
        raise ConfigError(f"{path}: enable_dc must be true or false")

    window_size = get(general, "window_size", "general")
    if isinstance(window_size, bool) or not isinstance(window_size, int) \
            or window_size < MIN_WINDOW_SIZE:
        raise ConfigError(
            f"{path}: window_size must be an integer >= {MIN_WINDOW_SIZE}")

    overlap = get(general, "overlap", "general")
    if isinstance(overlap, bool) or not isinstance(overlap, (int, float)) \
            or not 0.0 <= overlap < 1.0:
        raise ConfigError(f"{path}: overlap must be a number with 0 <= x < 1")

    window_fcn = get(general, "window_fcn", "general")
    if not isinstance(window_fcn, str) or window_fcn.lower() not in WINDOWS:
        raise ConfigError(
            f"{path}: window_fcn must be one of "
            f"{', '.join(n.capitalize() for n in WINDOWS)}")

    gains = []
    for key in ENVELOPE_KEYS:
        v = get(envelope, key, "envelope")
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not 0.0 <= v <= 1.0:
            raise ConfigError(
                f"{path}: envelope.{key} must be a number from 0 to 1")
        gains.append(float(v))

    return Config(
        enable_dc=enable_dc,
        window_size=window_size,
        overlap=float(overlap),
        window_fcn=window_fcn.lower(),
        envelope=np.array(gains),
    )
