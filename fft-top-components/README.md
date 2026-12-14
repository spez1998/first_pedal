# fft-top-components

Reduces a WAV file to the strongest FFT components in each short window, with
each component's level shaped by a configurable envelope.

## Usage

    uv run top-fft input.wav                      # uses the bundled config.toml
    uv run top-fft input.wav -c my_config.toml    # uses your own config
    uv run top-fft a.wav b.wav                    # several files -> a_top.wav, b_top.wav
    uv run top-fft input.wav -o out.wav
    uv run top-fft --show-config-path             # where the default config lives

## Configuration

The default config is `src/fft_top_components/config.toml`. Edit it in place,
or copy it elsewhere and pass `--config`.

`[config.general]`

| key           | meaning                                                     |
|---------------|-------------------------------------------------------------|
| `enable_dc`   | allow the 0 Hz bin to be picked as a top component          |
| `window_size` | FFT window length in samples (>= 16)                        |
| `overlap`     | window overlap fraction, `0 <= overlap < 1`                 |
| `window_fcn`  | `Hann`, `Hamming`, `Blackman` or `Rect` (case-insensitive)  |

`[config.envelope]`

In every window the eight strongest FFT bins are ranked by magnitude.
`first` is the strongest, `second` the next, ... `eighth`. Each value from
0 to 1 scales that bin's magnitude in the output (0 = dropped, 1 = full).
