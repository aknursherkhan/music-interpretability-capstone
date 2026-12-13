"""Validate the December spectral audit's PSD and summary functions on known signals."""

import numpy as np


def psd(y, sr, w=None):
    """One-sided PSD used in the original spectral audit."""
    n = len(y)
    w = np.ones(n) if w is None else w
    a = np.abs(np.fft.rfft(y * w)) ** 2 / (sr * np.sum(w * w))
    a[1:-1 if n % 2 == 0 else None] *= 2
    f = np.fft.rfftfreq(n, 1 / sr)
    assert np.isclose(a.sum() * sr / n, np.sum((y * w) ** 2) / np.sum(w * w), rtol=1e-12)
    return f, a


def stats(f, p):
    """Original percent-band powers, power centroid, and peak frequency."""
    return np.array([100 * p[f < edge].sum() / p.sum() for edge in (10, 20, 40, 60, 100, 200, 500)]
                    + [f @ p / p.sum(), f[np.argmax(p)]])


def main():
    for sr, duration in [(32000, 8), (44100, 5)]:
        n = duration * sr
        t = np.arange(n) / sr
        raw = 1.5 + 2 * np.cos(2 * np.pi * 50 * t) + np.cos(2 * np.pi * 1000 * t)
        y = raw - raw.mean()
        f, p = psd(y, sr)
        observed = stats(f, p)
        np.testing.assert_allclose(observed[[3, 6, 7, 8]], [80, 80, 240, 50], atol=1e-9)
        np.testing.assert_allclose(p.sum() * sr / n, 2.5, atol=1e-12)
        _, raw_p = psd(raw, sr)
        np.testing.assert_allclose(raw_p[0] * sr / n, 2.25, atol=1e-12)
        for seconds in (1, duration):
            window = np.hanning(seconds * sr)
            step = sr // 2 if seconds == 1 else n
            segments = [y[i:i + len(window)] for i in range(0, n - len(window) + 1, step)]
            spectra = [psd(segment - segment.mean(), sr, window) for segment in segments]
            values = stats(spectra[0][0], np.mean([p for _, p in spectra], axis=0))
            np.testing.assert_allclose(values[[3, 6, 7, 8]], [80, 80, 240, 50], atol=1e-5)
        print(f"{sr} Hz, {duration} s | peak {observed[8]:.1f} Hz | centroid {observed[7]:.1f} Hz | "
              f"<60 Hz {observed[3]:.1f}% | <500 Hz {observed[6]:.1f}% | "
              f"AC power {p.sum() * sr / n:.2f} | DC power {raw_p[0] * sr / n:.2f} | "
              "rectangular, Hann and Welch pass")

    sr = 32000
    t = np.arange(sr) / sr
    for frequency, idx in [(60, 3), (500, 6)]:
        f, p = psd(np.cos(2 * np.pi * frequency * t), sr)
        np.testing.assert_allclose(stats(f, p)[[idx, 7, 8]], [0, frequency, frequency], atol=1e-9)
    _, p = psd((-1.0) ** np.arange(sr), sr)
    np.testing.assert_allclose(p[-1] * sr / sr, 1.0, atol=1e-12)
    n = sr + 1
    k = n // 2
    _, p = psd(np.cos(2 * np.pi * k * np.arange(n) / n), sr)
    np.testing.assert_allclose(p[-1] * sr / n, 0.5, atol=1e-12)
    print("Strict 60/500 Hz edges, even-length Nyquist, and odd-length highest bin pass.")

    n = 8 * sr
    t = np.arange(n) / sr
    for frequency, expected in [(50, 0.5), (52.125, 0)]:
        folded = np.cos(2 * np.pi * frequency * t).reshape(-1, 640).mean(axis=0)
        np.testing.assert_allclose(np.mean(folded ** 2), expected, atol=1e-12)
    print("640-sample folding retains a phase-locked 50 Hz tone and cancels the 52.125 Hz control.")


if __name__ == "__main__":
    main()
