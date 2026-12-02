"""The downsample step's source summary stands in for re-reading the full-rate EDF.

Every test compares against what the later steps get by reading the EDF
themselves: the summary must give the same values, or not be used at all.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd

from hypnose_eeg.io.source_summary import load_source_summary, source_summary_path
from hypnose_eeg.preprocessing.detect_artifacts import (
    clipping_check_source,
    extract_features,
    read_edge_source,
    source_edge_fractions,
)
from hypnose_eeg.preprocessing.downsample_recordings import (
    EdfDownsampler,
    SourceSummarySettings,
)
from hypnose_eeg.preprocessing.prescan_artifacts import PrescanSettings, prescan_fif
from hypnose_eeg.qc.recording_integrity import check_pair
from hypnose_eeg.utils.config import DEFAULT_ARTIFACT_DETECTION_CONFIG_PATH

SFREQ = 512.0
N_EPOCHS = 30
EPOCH_SECONDS = 4.0
SESSION = Path("sub-066") / "ses-001_date-20260101" / "ephys"
STEM = "sub-066_ses-001_recording-concat"


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return function(*args, **kwargs)


def _write_edf(path: Path) -> None:
    """Three channels with clipping in EEG1A-B (epochs 5-6), a 3 s flat stretch
    on EEG2A-B, and one gap-like and one ordinary annotation."""
    rng = np.random.default_rng(0)
    n_samples = int(N_EPOCHS * EPOCH_SECONDS * SFREQ)
    data = rng.normal(0, 50e-6, (3, n_samples))
    start, stop = (int(epoch * EPOCH_SECONDS * SFREQ) for epoch in (5, 7))
    data[0, start:stop] *= 8
    data = np.clip(data, -200e-6, 200e-6)
    flat = slice(int(60 * SFREQ), int(63 * SFREQ))
    data[1, flat] = data[1, flat.start]
    info = mne.create_info(["EEG1A-B", "EEG2A-B", "EMG"], SFREQ, ["eeg", "eeg", "emg"])
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_meas_date(pd.Timestamp("2026-01-01T22:00:00Z").to_pydatetime())
    raw.set_annotations(mne.Annotations([30.0, 50.0], [0.0, 0.0], ["BAD boundary", "note"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.export(path, fmt="edf", overwrite=True, physical_range=(-250e-6, 250e-6), verbose="ERROR")


class SourceSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.rawdata, self.derivatives = root / "rawdata", root / "derivatives"
        self.edf = self.rawdata / SESSION / f"{STEM}.edf"
        _write_edf(self.edf)
        self.settings = SourceSummarySettings.from_configs()
        downsampler = EdfDownsampler(
            self.rawdata, self.derivatives, 128.0, source_summary=self.settings
        )
        self.result = _quiet(downsampler.downsample_file, self.edf)
        self.fif = Path(self.result.output_path)
        self.summary_path = source_summary_path(self.fif, self.edf)

    def read_fif(self):
        return mne.io.read_raw_fif(self.fif, preload=False, verbose="ERROR")

    def check_pair(self, min_gap_s: float | None = None):
        return _quiet(
            check_pair, self.edf, self.fif, duration_tolerance_s=0.5,
            min_gap_s=self.settings.min_gap_s if min_gap_s is None else min_gap_s,
            chunk_duration_s=self.settings.gap_scan_chunk_seconds,
        )

    def test_downsampling_writes_the_summary_beside_the_fif(self) -> None:
        self.assertTrue(self.summary_path.is_file())
        self.assertEqual(self.summary_path.parent, self.fif.parent)
        self.assertEqual(self.result.source_summary_path, str(self.summary_path))
        self.assertFalse(list(self.fif.parent.glob("*.partial")))

    def test_no_summary_when_turned_off(self) -> None:
        self.summary_path.unlink()
        downsampler = EdfDownsampler(self.rawdata, self.derivatives, 128.0, overwrite=True)
        result = _quiet(downsampler.downsample_file, self.edf)
        self.assertIsNone(result.source_summary_path)
        self.assertFalse(self.summary_path.exists())

    def test_edge_fractions_match_reading_the_edf(self) -> None:
        summary = load_source_summary(self.fif, self.edf)
        from_summary = summary.edge_fractions_for(["EEG1A-B", "EEG2A-B"], EPOCH_SECONDS)
        edf = mne.io.read_raw_edf(self.edf, preload=False, infer_types=True, verbose="ERROR")
        from_edf = source_edge_fractions(edf, ["EEG1A-B", "EEG2A-B"], EPOCH_SECONDS, 7)
        np.testing.assert_array_equal(from_summary, from_edf)
        self.assertGreater(from_summary[5, 0], 0.02)  # the clipping is there to find

    def test_clipping_check_uses_the_summary_without_opening_the_edf(self) -> None:
        with patch(
            "hypnose_eeg.preprocessing.detect_artifacts.read_edge_source",
            side_effect=AssertionError("the EDF was opened"),
        ):
            edge_source, fractions, origin = _quiet(
                clipping_check_source, self.read_fif(), self.fif, self.edf, EPOCH_SECONDS
            )
        self.assertIsNone(edge_source)
        self.assertEqual(origin, "edf_source_summary")
        self.assertEqual(fractions.shape, (N_EPOCHS, 2))

    def test_features_from_the_summary_equal_features_from_the_edf(self) -> None:
        def features(**edge):
            frame, *_ = extract_features(
                self.read_fif(), N_EPOCHS, EPOCH_SECONDS, 128.0, 8, 2048, 2.0, 1.0, 55.0,
                (20.0, 45.0), (49.0, 51.0), **edge,
            )
            return frame

        _, fractions, _ = _quiet(clipping_check_source, self.read_fif(), self.fif, self.edf, 4.0)
        edf = _quiet(read_edge_source, self.edf)
        pd.testing.assert_frame_equal(
            features(edge_fractions=fractions), features(edge_source=edf)
        )

    def test_prescan_output_is_the_same_with_or_without_the_summary(self) -> None:
        settings = PrescanSettings.from_yaml(DEFAULT_ARTIFACT_DETECTION_CONFIG_PATH, overwrite=True)
        out = Path(self._tmp.name) / "prescan"
        with_summary = _quiet(prescan_fif, self.fif, settings, out, self.edf)
        table_with = pd.read_parquet(with_summary["parquet_path"])
        self.summary_path.unlink()
        without_summary = _quiet(prescan_fif, self.fif, settings, out, self.edf)
        pd.testing.assert_frame_equal(table_with, pd.read_parquet(without_summary["parquet_path"]))
        self.assertGreaterEqual(len(table_with), 0)

    def test_integrity_check_from_the_summary_matches_reading_the_edf(self) -> None:
        with patch("mne.io.read_raw_edf", side_effect=AssertionError("the EDF was opened")):
            result, gaps = self.check_pair()
        self.summary_path.unlink()
        expected_result, expected_gaps = self.check_pair()
        self.assertEqual(result, expected_result)
        self.assertEqual(gaps, expected_gaps)
        kinds = sorted({gap.kind for gap in gaps})
        self.assertEqual(kinds, ["annotation", "constant_or_nonfinite_signal"])
        self.assertTrue(any(gap.start_s <= 60.0 and gap.end_s >= 63.0 for gap in gaps))

    def test_a_longer_minimum_gap_still_uses_the_summary(self) -> None:
        with patch("mne.io.read_raw_edf", side_effect=AssertionError("the EDF was opened")):
            result, gaps = self.check_pair(min_gap_s=5.0)
        self.summary_path.unlink()
        self.assertEqual((result, gaps), self.check_pair(min_gap_s=5.0))

    def test_a_shorter_minimum_gap_reads_the_edf(self) -> None:
        summary = load_source_summary(self.fif, self.edf)
        self.assertIsNone(summary.signal_gap_samples_for(self.settings.min_gap_s / 2))
        with patch("mne.io.read_raw_edf", wraps=mne.io.read_raw_edf) as read_edf:
            self.check_pair(min_gap_s=self.settings.min_gap_s / 2)
        read_edf.assert_called_once()

    def test_a_changed_edf_makes_the_summary_stale(self) -> None:
        stat = self.edf.stat()
        os.utime(self.edf, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        self.assertIsNone(_quiet(load_source_summary, self.fif, self.edf))
        _, fractions, origin = _quiet(
            clipping_check_source, self.read_fif(), self.fif, self.edf, EPOCH_SECONDS
        )
        self.assertIsNone(fractions)
        self.assertEqual(origin, "edf")

    def test_another_epoch_length_reads_the_edf(self) -> None:
        _, fractions, origin = _quiet(
            clipping_check_source, self.read_fif(), self.fif, self.edf, 2.0
        )
        self.assertIsNone(fractions)
        self.assertEqual(origin, "edf")

    def test_changed_channel_labels_make_the_summary_stale(self) -> None:
        with patch(
            "hypnose_eeg.io.source_summary.default_channel_labels",
            return_value=("EEG1A-B", "EMG"),
        ):
            self.assertIsNone(_quiet(load_source_summary, self.fif, self.edf))

    def test_an_unreadable_summary_is_ignored(self) -> None:
        self.summary_path.write_bytes(b"not an npz")
        self.assertIsNone(_quiet(load_source_summary, self.fif, self.edf))


if __name__ == "__main__":
    unittest.main()
