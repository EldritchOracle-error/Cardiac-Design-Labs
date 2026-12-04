#This module will make a window of 300 samples at ground-truth R Peak locations and applies Z Score Normalization

#preprocessing

import numpy as np


def extract_beat_window(
    signal: np.ndarray, r_peak_idx: int, window_size: int = 300
) -> np.ndarray:
  """Extracts a fixed-size window centered around the R-peak.
    Default: 100 samples before R-peak, 200 samples after R-peak (Total 300 samples
    at 360 Hz). 
    In MIT-BIH dataset, ECG signal is sampled at 360 samples per second. Which means that
    1 sample = 2.77 ms 

    100 Samples before R-peak = 100 * 2.77 ms = 277 ms
    200 Samples after R-peak = 200 * 2.77 ms = 554 ms
  """
  pre_samples = 100
  post_samples = window_size - pre_samples

  start_idx = r_peak_idx - pre_samples
  end_idx = r_peak_idx + post_samples

  # Pad with zeros if window goes out of signal bounds:
  if start_idx < 0 or end_idx > len(signal):
    padded_signal = np.pad(
        signal,
        (max(0, -start_idx), max(0, end_idx - len(signal))),
        mode='constant',
        constant_values=0,
    )
    # Adjusting the indices after padding
    start_idx = max(0, start_idx) + max(0, -start_idx)
    end_idx = start_idx + window_size
    beat = padded_signal[start_idx:end_idx]
  else:
    beat = signal[start_idx:end_idx]

  return beat


def normalize_beat(beat: np.ndarray) -> np.ndarray:
  """Applies zero-mean, unit-variance Z-score normalization per beat."""
  mean_val = np.mean(beat)
  std_val = np.std(beat)
  if std_val < 1e-8:
    return beat - mean_val
  return (beat - mean_val) / std_val


def preprocess_single_beat(
    signal: np.ndarray, r_peak_idx: int
) -> np.ndarray:
  """Full preprocessing pipeline for a single extracted ECG beat."""
  raw_beat = extract_beat_window(signal, r_peak_idx, window_size=300)
  normalized_beat = normalize_beat(raw_beat)
  return normalized_beat.astype(np.float32)
