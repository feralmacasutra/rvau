"""EBU R128 loudness normalisation and a look-ahead true-peak limiter.

Every utterance is brought to the same integrated loudness (default
-20 LUFS) and a -1 dBTP ceiling, so a quiet 10 s phone clip and a loud
3 h podcast produce training data with the same acoustic energy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyloudnorm as pyln
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import resample_poly

TRUE_PEAK_OVERSAMPLE = 4
MAX_GAIN_DB = 30.0  # never boost a near-silent clip into a wall of noise


@dataclass(frozen=True)
class LoudnessReport:
    input_lufs: float
    output_lufs: float
    gain_db: float
    input_true_peak_dbfs: float
    output_true_peak_dbfs: float
    limiter_max_reduction_db: float


def true_peak(audio: np.ndarray, oversample: int = TRUE_PEAK_OVERSAMPLE) -> float:
    """Inter-sample peak (linear), per ITU-R BS.1770-4 Annex 2 style oversampling."""
    if audio.size == 0:
        return 0.0
    up = resample_poly(audio.astype(np.float64), oversample, 1)
    return float(max(np.max(np.abs(up)), np.max(np.abs(audio))))


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def lookahead_limiter(audio: np.ndarray, sr: int, ceiling_dbfs: float = -1.0,
                      lookahead_ms: float = 5.0) -> tuple[np.ndarray, float]:
    """Offline brick-wall limiter with smooth gain.

    gain_raw[n] = min(1, ceiling / |x[n]|). A forward min-filter of length L
    followed by a length-L moving average guarantees gain[p] <= gain_raw[p]
    at every peak p (every averaged value is a min over a window containing
    p), while ramping down over L samples instead of clicking.
    Returns (limited audio, max gain reduction in dB).
    """
    x = audio.astype(np.float64)
    ceiling = 10 ** (ceiling_dbfs / 20)
    mag = np.abs(x)
    if mag.max(initial=0.0) <= ceiling:
        return audio.astype(np.float32), 0.0
    L = max(2, int(sr * lookahead_ms / 1000))
    g_raw = np.minimum(1.0, ceiling / np.maximum(mag, 1e-12))
    # m[n] = min(g_raw[n : n+L])   (forward-looking window)
    m = minimum_filter1d(g_raw, size=L, origin=-(L // 2), mode="nearest")
    # s[n] = mean(m[n-L+1 : n+1])  (backward-looking average)
    s = uniform_filter1d(m, size=L, origin=(L - 1) // 2, mode="nearest")
    s = np.minimum(s, 1.0)
    y = x * s
    # Floating-point safety: hard clamp anything that still pokes over.
    np.clip(y, -ceiling, ceiling, out=y)
    return y.astype(np.float32), -_db(float(s.min()))


def normalize(audio: np.ndarray, sr: int, target_lufs: float = -20.0,
              true_peak_dbfs: float = -1.0) -> tuple[np.ndarray, LoudnessReport]:
    """Gain to ``target_lufs`` then limit inter-sample peaks to ``true_peak_dbfs``."""
    x = np.asarray(audio, dtype=np.float32)
    meter = pyln.Meter(sr)  # BS.1770-4 K-weighting, 400 ms gated blocks
    if x.size < int(0.4 * sr):
        raise ValueError("Clip shorter than 400 ms cannot be loudness-measured")
    in_lufs = float(meter.integrated_loudness(x))
    in_tp = _db(true_peak(x))
    if not np.isfinite(in_lufs):  # digital silence
        return x, LoudnessReport(in_lufs, in_lufs, 0.0, in_tp, in_tp, 0.0)

    gain_db = float(np.clip(target_lufs - in_lufs, -MAX_GAIN_DB, MAX_GAIN_DB))
    y = x * np.float32(10 ** (gain_db / 20))

    # Limit against the true peak: run the sample-peak limiter with a
    # ceiling lowered by the measured inter-sample overshoot, iterate twice.
    reduction = 0.0
    for _ in range(3):
        tp = true_peak(y)
        if _db(tp) <= true_peak_dbfs + 0.05:
            break
        overshoot_db = _db(tp) - _db(float(np.max(np.abs(y))))
        y, red = lookahead_limiter(y, sr, ceiling_dbfs=true_peak_dbfs - overshoot_db - 0.1)
        reduction = max(reduction, red)
    out_lufs = float(meter.integrated_loudness(y))
    return y, LoudnessReport(in_lufs, out_lufs, gain_db, in_tp, _db(true_peak(y)), reduction)
