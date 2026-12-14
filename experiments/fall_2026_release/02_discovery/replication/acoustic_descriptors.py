"""Original discovery audio descriptors extracted for the private replay."""
import subprocess

import numpy as np

from shared import resident


def measurements(audio):
    x = np.frombuffer(audio, dtype="<f4").astype(float)
    if x.size < 159_800 or not np.isfinite(x).all():
        return {"audio_qc": "short_or_nonfinite", "decoded_samples": int(x.size)}
    rms = max(float(np.sqrt(np.mean(x ** 2))), 1e-12)
    peak = float(np.max(np.abs(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, 2048)[::512]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(2048), axis=1))
    energy = np.mean(spectrum ** 2, axis=0)
    hz = np.fft.rfftfreq(2048, 1 / 32000)
    return dict(audio_qc="measured", rms_dbfs=20 * np.log10(rms), peak=peak,
                crest_db=20 * np.log10(max(peak, 1e-12) / rms),
                centroid_hz=float(np.sum(hz * energy) / max(np.sum(energy), 1e-12)),
                bandwidth_95_hz=float(hz[np.searchsorted(np.cumsum(energy), .95 * np.sum(energy))]),
                spectral_flatness=float(np.exp(np.mean(np.log(energy + 1e-12))) / (np.mean(energy) + 1e-12)),
                energy_above_8khz_fraction=float(energy[hz >= 8000].sum() / max(np.sum(energy), 1e-12)),
                clipping_fraction=float(np.mean(np.abs(x) >= .999)))


def decode_discovery(path, start):
    if not resident(path):
        return {"audio_qc": "absent_or_nonresident"}
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
         "-ss", f"{start:.4f}", "-t", "5", "-ac", "1", "-ar", "32000", "-f", "f32le", "-"],
        capture_output=True,
    )
    return {"audio_qc": "decode_failed"} if proc.returncode else measurements(proc.stdout)
