"""Downsampling cuts off an EDF's all-zero tail; provenance and QC report it."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import tempfile
import unittest
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from hypnose_eeg.io.source_summary import source_summary_path
from hypnose_eeg.preprocessing import downsample_recordings
from hypnose_eeg.preprocessing.detect_artifacts import clipping_check_source
from hypnose_eeg.preprocessing.downsample_recordings import (
    EdfDownsampler,
    SourceSummarySettings,
    fast_fft_npad,
)
from hypnose_eeg.qc.recording_integrity import check_pair_against
from hypnose_eeg.qc.summary_qc import integrity_section_status
from hypnose_eeg.utils.provenance import provenance_path
from hypnose_eeg.utils.trailing_zeros import trimmed_seconds

SFREQ = 512.0
TOTAL_S, KEPT_S = 120, 70
TAIL_S = TOTAL_S - KEPT_S
SESSION = Path("sub-066") / "ses-001_date-20260101" / "ephys"


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return function(*args, **kwargs)


def _write_edf(path: Path, *, kept_s: int = KEPT_S) -> None:
    """Signal for `kept_s`, then every channel 0 to `TOTAL_S`. Exported with
    MNE's default per-channel range, which -- like the April exports -- reads a
    stored 0 back as a tiny constant rather than exactly 0."""
    data = np.random.default_rng(0).normal(0, 50e-6, (3, int(TOTAL_S * SFREQ)))
    data[:, int(kept_s * SFREQ):] = 0.0
    info = mne.create_info(["EEG1A-B", "EEG2A-B", "EMG"], SFREQ, ["eeg", "eeg", "emg"])
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_meas_date(pd.Timestamp("2026-04-27T16:27:01Z").to_pydatetime())
    raw.set_annotations(mne.Annotations([30.0, 100.0], [0.0, 0.0], ["BAD boundary", "note"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.export(path, fmt="edf", overwrite=True, verbose="ERROR")


class TrailingZeroTrimTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.rawdata, self.derivatives = root / "rawdata", root / "derivatives"
        self.edf = self.rawdata / SESSION / "sub-066_ses-001_recording-001.edf"
        _write_edf(self.edf)

    def downsample(self, **kwargs):
        downsampler = EdfDownsampler(
            self.rawdata, self.derivatives, 128.0, overwrite=True,
            source_summary=SourceSummarySettings.from_configs(), **kwargs,
        )
        return _quiet(downsampler.downsample_file, self.edf)

    def read_fif(self, result):
        return mne.io.read_raw_fif(result.output_path, preload=False, verbose="ERROR")

    def test_the_tail_is_cut_off_and_the_fif_marked(self) -> None:
        result = self.downsample()
        self.assertEqual(result.n_samples, KEPT_S * 128)
        self.assertAlmostEqual(result.trailing_zeros_trimmed_s, TAIL_S)
        fif = self.read_fif(result)
        self.assertAlmostEqual(trimmed_seconds(fif.annotations), TAIL_S, places=6)
        self.assertIn("BAD boundary", fif.annotations.description)
        self.assertNotIn("note", fif.annotations.description)  # it was in the tail

    def test_provenance_records_the_trim_and_the_padding(self) -> None:
        result = self.downsample()
        record = json.loads(provenance_path(result.output_path).read_text())
        self.assertEqual(record["stage"], "downsample")
        self.assertEqual(record["inputs"]["edf_path"], str(self.edf))
        zeros = record["parameters"]["trailing_zeros"]
        self.assertEqual(zeros["edf_n_times"], TOTAL_S * 512)
        self.assertEqual(zeros["kept_n_times"], KEPT_S * 512)
        self.assertEqual(zeros["trimmed_n_times"], TAIL_S * 512)
        self.assertAlmostEqual(zeros["trimmed_seconds"], TAIL_S)
        self.assertEqual(
            record["parameters"]["resample"]["npad"], fast_fft_npad(KEPT_S * 512, 0.25)
        )

    def test_the_tail_is_kept_when_trimming_is_off(self) -> None:
        result = self.downsample(trailing_zeros_min_s=None)
        self.assertEqual(result.n_samples, TOTAL_S * 128)
        self.assertEqual(result.trailing_zeros_trimmed_s, 0.0)
        self.assertEqual(trimmed_seconds(self.read_fif(result).annotations), 0.0)
        record = json.loads(provenance_path(result.output_path).read_text())
        self.assertFalse(record["parameters"]["trailing_zeros"]["trim"])

    def test_a_tail_shorter_than_the_minimum_is_kept(self) -> None:
        result = self.downsample(trailing_zeros_min_s=TAIL_S + 1.0)
        self.assertEqual(result.n_samples, TOTAL_S * 128)

    def test_the_cli_flag_keeps_the_tail(self) -> None:
        manifest = Path(self._tmp.name) / "manifest.csv"
        _quiet(
            downsample_recordings.main,
            ["--source-dir", str(self.rawdata), "--sink-dir", str(self.derivatives),
             "--manifest", str(manifest), "--target-sfreq", "128", "--keep-trailing-zeros",
             "--no-source-summary"],
        )
        row = pd.read_csv(manifest).iloc[0]
        self.assertEqual(row["n_samples"], TOTAL_S * 128)
        self.assertEqual(row["trailing_zeros_trimmed_s"], 0.0)

    def test_an_all_zero_recording_fails_with_its_reason(self) -> None:
        _write_edf(self.edf, kept_s=0)
        downsampler = EdfDownsampler(self.rawdata, self.derivatives, 128.0)
        (result,) = _quiet(downsampler.downsample_all)
        self.assertEqual(result.status, "failed")
        self.assertIn("zero on every channel", result.error)

    def check(self, result):
        return _quiet(check_pair_against, self.edf, Path(result.output_path))

    def test_integrity_reports_the_trimmed_tail_for_review(self) -> None:
        integrity, gaps = self.check(self.downsample())
        self.assertAlmostEqual(integrity.edf_duration_s, TOTAL_S)
        self.assertAlmostEqual(integrity.fif_duration_s, KEPT_S)
        self.assertAlmostEqual(integrity.edf_trailing_zeros_trimmed_s, TAIL_S)
        self.assertLess(abs(integrity.edf_fif_difference_s), 0.01)
        self.assertEqual(integrity.status, "review")
        tail = gaps[-1]
        self.assertEqual(tail.kind, "trailing_zeros_trimmed")
        self.assertAlmostEqual(tail.start_s, KEPT_S)
        self.assertAlmostEqual(tail.end_s, TOTAL_S)
        self.assertEqual(integrity_section_status(integrity, 0.5), "review")

    def test_integrity_without_the_summary_gives_the_same_report(self) -> None:
        result = self.downsample()
        with_summary = self.check(result)
        source_summary_path(result.output_path, self.edf).unlink()
        self.assertEqual(self.check(result), with_summary)

    def test_a_duration_mismatch_goes_to_review(self) -> None:
        integrity, _ = self.check(self.downsample())
        self.assertEqual(
            integrity_section_status(
                dataclasses.replace(integrity, edf_fif_difference_s=5.0), 0.5
            ),
            "review",
        )
        untrimmed_mismatch = dataclasses.replace(
            integrity, edf_trailing_zeros_trimmed_s=0.0, edf_fif_difference_s=5.0
        )
        self.assertEqual(integrity_section_status(untrimmed_mismatch, 0.5), "review")
        untrimmed = dataclasses.replace(integrity, edf_trailing_zeros_trimmed_s=0.0)
        self.assertEqual(integrity_section_status(untrimmed, 0.5), "pass")

    def test_the_clipping_check_reads_only_the_kept_part_of_the_edf(self) -> None:
        result = self.downsample()
        source_summary_path(result.output_path, self.edf).unlink()
        edge_source, _, origin = _quiet(
            clipping_check_source, self.read_fif(result), result.output_path, self.edf, 4.0
        )
        self.assertEqual(origin, "edf")
        self.assertEqual(edge_source.n_times, KEPT_S * 512)


if __name__ == "__main__":
    unittest.main()
