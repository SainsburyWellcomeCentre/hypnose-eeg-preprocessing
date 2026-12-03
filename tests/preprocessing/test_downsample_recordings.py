"""Downsampling pads MNE's FFT resampler to fast lengths rather than powers of two."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from math import ceil, log2
from pathlib import Path
from unittest.mock import patch

import mne
import numpy as np
from scipy import signal

from hypnose_eeg.preprocessing import downsample_recordings
from hypnose_eeg.preprocessing.downsample_recordings import EdfDownsampler, fast_fft_npad

CHANNELS = ["EEG1A-B", "EEG2A-B", "EMG"]
TYPES = ["eeg", "eeg", "emg"]


def _five_smooth(value: int) -> bool:
    for prime in (2, 3, 5):
        while value % prime == 0:
            value //= prime
    return value == 1


def _mne_minimum_length(n_times: int) -> int:
    return n_times + min(n_times // 8, 100) * 2


def _raw(data: np.ndarray, sfreq: float) -> mne.io.RawArray:
    return mne.io.RawArray(data, mne.create_info(CHANNELS, sfreq, TYPES), verbose="ERROR")


class FastFftPaddingTests(unittest.TestCase):
    def test_the_padded_length_is_fast_and_shorter_than_the_power_of_two(self) -> None:
        for n_times in (61_440, 15_001, 358_594_048, 358_594_049, 705_116_160):
            for ratio in (0.25, 0.128):
                with self.subTest(n_times=n_times, ratio=ratio):
                    npad = fast_fft_npad(n_times, ratio)
                    self.assertIsInstance(npad, int)
                    length = n_times + 2 * npad
                    self.assertTrue(_five_smooth(length))
                    self.assertGreaterEqual(length, _mne_minimum_length(n_times))
                    self.assertLess(length, 2 ** ceil(log2(_mne_minimum_length(n_times))))

    def test_a_194_hour_recording_is_padded_by_under_half_a_percent(self) -> None:
        n_times = 358_594_048  # sub-055 ses-009: npad="auto" pads it to 1.5x
        length = n_times + 2 * fast_fft_npad(n_times, 0.25)
        self.assertEqual(length, 360_000_000)
        self.assertTrue(_five_smooth(length // 4))  # the inverse transform is fast too

    def test_an_odd_length_is_not_padded_far_for_a_fast_inverse(self) -> None:
        n_times = 358_594_049  # MNE pads both ends equally: the length stays odd
        length = n_times + 2 * fast_fft_npad(n_times, 0.128)
        self.assertLess(length / n_times, 1.01)

    def test_auto_when_the_power_of_two_is_already_the_shortest(self) -> None:
        self.assertEqual(fast_fft_npad(1_071_042_560, 0.25), "auto")
        self.assertEqual(fast_fft_npad(7, 0.25), "auto")
        # Odd, so only an odd length will do, and none of 3^a 5^b lies before 2^16.
        self.assertEqual(fast_fft_npad(61_441, 0.25), "auto")

    def test_the_resampled_signal_matches_npad_auto(self) -> None:
        sfreq = 512.0
        n_times = int(600 * sfreq) + 3
        data = np.random.default_rng(0).normal(0, 50e-6, (3, n_times))
        auto = _raw(data, sfreq).resample(128.0, npad="auto", verbose="ERROR")
        fast = _raw(data, sfreq).resample(
            128.0, npad=fast_fft_npad(n_times, 0.25), verbose="ERROR"
        )
        self.assertEqual(fast.n_times, auto.n_times)
        frequencies, auto_psd = signal.welch(auto.get_data(), 128.0, nperseg=512)
        _, fast_psd = signal.welch(fast.get_data(), 128.0, nperseg=512)
        below_55 = (frequencies >= 0.5) & (frequencies < 55.0)
        np.testing.assert_allclose(
            fast_psd[:, below_55].sum(axis=1), auto_psd[:, below_55].sum(axis=1), rtol=1e-4
        )

    def test_the_downsampler_resamples_with_the_fast_padding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rawdata = Path(tmp) / "rawdata"
            edf = rawdata / "sub-066" / "ses-001_date-20260101" / "ephys" / "rec.edf"
            edf.parent.mkdir(parents=True)
            data = np.random.default_rng(1).normal(0, 50e-6, (3, 512 * 120))
            _raw(data, 512.0).export(
                edf, fmt="edf", physical_range=(-250e-6, 250e-6), verbose="ERROR"
            )
            downsampler = EdfDownsampler(rawdata, Path(tmp) / "derivatives", 128.0)
            with patch.object(
                downsample_recordings, "fast_fft_npad", wraps=fast_fft_npad
            ) as padding, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                result = downsampler.downsample_file(edf)
        padding.assert_called_once_with(512 * 120, 0.25)
        self.assertEqual(result.n_samples, 128 * 120)


if __name__ == "__main__":
    unittest.main()
