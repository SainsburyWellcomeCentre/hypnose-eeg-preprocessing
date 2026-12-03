"""Finding the all-zero tail of a recording, and marking a FIF it was cut from."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from hypnose_eeg.utils.trailing_zeros import (
    crop_to_samples,
    drop_trimmed_tail,
    mark_trimmed,
    trailing_zero_start,
    trimmed_seconds,
)


class FakeRaw:
    """Just what `trailing_zero_start` reads, and a log of the samples read."""

    def __init__(self, data: np.ndarray) -> None:
        self._data = data
        self.n_times = data.shape[1]
        self.reads: list[tuple[int, int]] = []

    def get_data(self, *, start: int, stop: int) -> np.ndarray:
        self.reads.append((start, stop))
        return self._data[:, start:stop]


CHUNK_70 = 3 * 8 * 70  # bytes of 70 samples of 3 float64 channels


def _signal(n_times: int = 1000) -> np.ndarray:
    return np.random.default_rng(0).normal(0, 50e-6, (3, n_times))


class TrailingZeroStartTests(unittest.TestCase):
    def test_finds_where_a_zero_tail_starts_across_chunks(self) -> None:
        data = _signal()
        data[:, 600:] = 0.0
        self.assertEqual(trailing_zero_start(FakeRaw(data), max_chunk_bytes=CHUNK_70), 600)

    def test_a_stored_zero_read_back_as_a_tiny_constant_counts(self) -> None:
        data = _signal()
        data[:, 600:] = np.array([[4.5e-10], [4.5e-10], [-1.3e-9]])  # EDF scaling residue
        self.assertEqual(trailing_zero_start(FakeRaw(data), max_chunk_bytes=CHUNK_70), 600)

    def test_a_channel_still_changing_ends_the_tail_there(self) -> None:
        data = _signal()
        data[:2, 600:] = 0.0
        data[2, 800:] = 0.0
        self.assertEqual(trailing_zero_start(FakeRaw(data)), 800)

    def test_a_flat_tail_away_from_zero_is_not_trimmed(self) -> None:
        data = _signal()
        data[:, 600:] = 50e-6
        self.assertEqual(trailing_zero_start(FakeRaw(data)), 1000)

    def test_a_recording_ending_in_signal_has_no_tail(self) -> None:
        self.assertEqual(trailing_zero_start(FakeRaw(_signal())), 1000)

    def test_an_all_zero_recording_is_all_tail(self) -> None:
        self.assertEqual(trailing_zero_start(FakeRaw(np.zeros((3, 1000)))), 0)

    def test_a_non_finite_value_ends_the_tail(self) -> None:
        data = _signal()
        data[:, 600:] = 0.0
        data[0, 900] = np.nan
        self.assertEqual(trailing_zero_start(FakeRaw(data)), 901)

    def test_reads_only_the_tail_and_the_chunk_before_it(self) -> None:
        data = _signal()
        data[:, 600:] = 0.0
        raw = FakeRaw(data)
        trailing_zero_start(raw, max_chunk_bytes=3 * 8 * 100)  # 100-sample chunks
        self.assertEqual(min(start for start, _ in raw.reads), 500)


class MarkTests(unittest.TestCase):
    def _raw(self, n_times: int = 5000) -> mne.io.RawArray:
        info = mne.create_info(["EEG1A-B", "EEG2A-B", "EMG"], 512.0, ["eeg", "eeg", "emg"])
        raw = mne.io.RawArray(_signal(n_times), info, verbose="ERROR")
        raw.set_meas_date(pd.Timestamp("2026-04-27T16:27:01Z").to_pydatetime())
        return raw

    def test_the_mark_survives_a_fif_round_trip(self) -> None:
        raw = self._raw()
        mark_trimmed(raw, 615_234.123456)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x_raw.fif"
            raw.save(path, verbose="ERROR")
            back = mne.io.read_raw_fif(path, preload=False, verbose="ERROR")
            self.assertAlmostEqual(trimmed_seconds(back.annotations), 615_234.123456, places=6)
            (onset,) = back.annotations.onset
            self.assertLess(onset - back.first_time, back.times[-1])

    def test_an_unmarked_fif_trimmed_nothing(self) -> None:
        self.assertEqual(trimmed_seconds(self._raw().annotations), 0.0)

    def test_crop_to_samples_is_exact(self) -> None:
        raw = self._raw()
        crop_to_samples(raw, 777)
        self.assertEqual(raw.n_times, 777)

    def test_drop_trimmed_tail_keeps_what_the_fif_kept(self) -> None:
        raw = self._raw(5000)
        drop_trimmed_tail(raw, 1000 / 512.0)
        self.assertEqual(raw.n_times, 4000)


if __name__ == "__main__":
    unittest.main()
