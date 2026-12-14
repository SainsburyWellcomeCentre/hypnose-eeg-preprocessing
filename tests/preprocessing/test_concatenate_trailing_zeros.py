"""Concatenation cuts each part's zero tail before joining, which places the
parts at their own start times; the trims are marked, listed and reported."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from hypnose_eeg.io.source_summary import source_summary_path
from hypnose_eeg.preprocessing.concatenate_recordings import EdfSessionConcatenator
from hypnose_eeg.preprocessing.downsample_recordings import EdfDownsampler, SourceSummarySettings
from hypnose_eeg.qc.recording_integrity import (
    check_pair_against,
    integrity_status,
    trimmed_percent,
)
from hypnose_eeg.utils.provenance import provenance_path
from hypnose_eeg.utils.trailing_zeros import concat_part_trims, trimmed_seconds

SFREQ = 512.0
START = pd.Timestamp("2026-04-27T16:00:00Z").to_pydatetime()
SESSION = Path("sub-066") / "ses-001_date-20260101" / "ephys"
# Part 1: 60 s of signal, then zeros to 360 s -- well past part 2's start at 90 s,
# as in the April exports. Part 2: 60 s of signal, then 100 s of zeros.
PART_1 = dict(start_s=0, signal_s=60, total_s=360, seed=1)
PART_2 = dict(start_s=90, signal_s=60, total_s=160, seed=2)


def _status(integrity, duration_tolerance_s):
    """The integrity status with the configured limits: gaps 10% or 6 h,
    trimmed zeros 10%."""
    return integrity_status(
        integrity,
        duration_tolerance_s=duration_tolerance_s,
        max_gap_percent=10.0,
        max_longest_gap_s=21600.0,
        max_trimmed_percent=10.0,
    )


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return function(*args, **kwargs)


def _part_data(signal_s: int, total_s: int, seed: int) -> np.ndarray:
    data = np.random.default_rng(seed).normal(0, 50e-6, (3, int(total_s * SFREQ)))
    data[:, int(signal_s * SFREQ):] = 0.0
    return data


def _write_part(path: Path, *, start_s: int, signal_s: int, total_s: int, seed: int) -> None:
    info = mne.create_info(["EEG1A-B", "EEG2A-B", "EMG"], SFREQ, ["eeg", "eeg", "emg"])
    raw = mne.io.RawArray(_part_data(signal_s, total_s, seed), info, verbose="ERROR")
    raw.set_meas_date(START + timedelta(seconds=start_s))
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.export(path, fmt="edf", overwrite=True, verbose="ERROR")


def _annotations(raw) -> list[tuple[float, float, str]]:
    return [(a["onset"], a["duration"], a["description"]) for a in raw.annotations]


class ConcatenateTrailingZerosTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.rawdata, self.derivatives = root / "rawdata", root / "derivatives"
        self.session = self.rawdata / SESSION
        self.parts = [
            self.session / "sub-066_ses-001_recording-001.edf",
            self.session / "sub-066_ses-001_recording-002.edf",
        ]
        _write_part(self.parts[0], **PART_1)
        _write_part(self.parts[1], **PART_2)

    def concatenate(self, **kwargs):
        concatenator = EdfSessionConcatenator(self.rawdata, overwrite=True, **kwargs)
        (result,) = _quiet(concatenator.concatenate_all)
        return concatenator, result

    def read_concat(self, result):
        return mne.io.read_raw_edf(result.edf_output_path, preload=True, verbose="ERROR")

    def test_parts_without_their_tails_are_placed_at_their_start_times(self) -> None:
        _, result = self.concatenate()
        self.assertEqual(result.status, "written")
        self.assertEqual(result.trailing_zeros_trimmed_seconds, [300.0, 100.0])
        self.assertEqual(result.gap_seconds, [30.0])  # part 2 starts 30 s after part 1 stops
        self.assertAlmostEqual(result.duration_seconds, 150.0)
        concat = self.read_concat(result)
        boundary = [a for a in _annotations(concat) if a[2].startswith("CONCAT_BOUNDARY")]
        self.assertAlmostEqual(boundary[0][0], 90.0)
        # Part 2's signal really sits at its start time, 90 s in.
        expected = _part_data(60, 160, 2)[:, :512]
        np.testing.assert_allclose(
            concat.get_data(start=int(90 * SFREQ), stop=int(90 * SFREQ) + 512), expected,
            atol=0.01e-6,
        )

    def test_each_trimmed_part_is_marked_in_its_last_kept_second(self) -> None:
        _, result = self.concatenate()
        trims = concat_part_trims(_annotations(self.read_concat(result)))
        self.assertEqual(
            [(round(onset), seconds, part) for onset, seconds, part in trims],
            [(59, 300.0, self.parts[0].name), (149, 100.0, self.parts[1].name)],
        )

    def test_the_mark_is_not_taken_for_a_downsampling_trim(self) -> None:
        _, result = self.concatenate()
        self.assertEqual(trimmed_seconds(self.read_concat(result).annotations), 0.0)

    def test_keeping_the_tails_places_part_two_after_part_ones_zeros(self) -> None:
        _, result = self.concatenate(trailing_zeros_min_s=None)
        self.assertEqual(result.gap_seconds, [0.0])
        self.assertAlmostEqual(result.duration_seconds, 360.0 + 160.0)
        self.assertEqual(concat_part_trims(_annotations(self.read_concat(result))), [])

    def test_parts_overlapping_after_trimming_are_reported(self) -> None:
        _write_part(self.parts[1], **{**PART_2, "start_s": 30})
        concatenator = EdfSessionConcatenator(self.rawdata, overwrite=True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            concatenator.concatenate_all()
        self.assertIn("starts 30.0 s before", out.getvalue())

    def test_an_all_zero_part_fails_the_session_with_its_reason(self) -> None:
        _write_part(self.parts[0], **{**PART_1, "signal_s": 0})
        _, result = self.concatenate()
        self.assertEqual(result.status, "failed")
        self.assertIn("recording-001.edf is zero on every channel", result.error)

    def test_the_manifest_lists_each_parts_trim(self) -> None:
        concatenator, result = self.concatenate()
        manifest = Path(self._tmp.name) / "manifest.csv"
        concatenator.write_manifest([result], manifest)
        row = pd.read_csv(manifest).iloc[0]
        self.assertEqual(row["trailing_zeros_trimmed_seconds"], "300.000|100.000")

    def downsample_and_check(self):
        _, result = self.concatenate()
        downsampler = EdfDownsampler(
            self.rawdata, self.derivatives, 128.0,
            source_summary=SourceSummarySettings.from_configs(),
        )
        downsampled = _quiet(downsampler.downsample_file, Path(result.edf_output_path))
        fif = Path(downsampled.output_path)
        return result, fif, _quiet(check_pair_against, Path(result.edf_output_path), fif)

    def test_qc_reports_the_parts_trims_for_review(self) -> None:
        _, _, (integrity, gaps) = self.downsample_and_check()
        self.assertEqual(integrity.edf_trailing_zeros_trimmed_s, 0.0)
        self.assertAlmostEqual(integrity.concat_parts_trailing_zeros_trimmed_s, 400.0)
        self.assertEqual(integrity.status, "review")
        self.assertEqual(_status(integrity, 0.5), "review")
        part_gaps = [gap for gap in gaps if gap.kind == "concat_part_zeros_trimmed"]
        self.assertEqual(len(part_gaps), 2)
        self.assertIn(self.parts[0].name, part_gaps[0].detail)
        untrimmed = dataclasses.replace(
            integrity, concat_parts_trailing_zeros_trimmed_s=0.0,
            edf_gap_percent=0.0, edf_longest_gap_s=0.0,
        )
        self.assertEqual(_status(untrimmed, 0.5), "pass")
        # 10 s off the parts of a 150 s EDF is 10 of 160 s: 6.25%, so it passes.
        self.assertAlmostEqual(integrity.edf_duration_s, 150.0)
        slightly = dataclasses.replace(untrimmed, concat_parts_trailing_zeros_trimmed_s=10.0)
        self.assertAlmostEqual(trimmed_percent(slightly), 6.25)
        self.assertEqual(_status(slightly, 0.5), "pass")

    def test_qc_without_the_summary_gives_the_same_report(self) -> None:
        result, fif, with_summary = self.downsample_and_check()
        source_summary_path(fif, result.edf_output_path).unlink()
        self.assertEqual(
            _quiet(check_pair_against, Path(result.edf_output_path), fif), with_summary
        )

    def test_downsample_provenance_lists_the_parts_trims(self) -> None:
        _, fif, _ = self.downsample_and_check()
        record = json.loads(provenance_path(fif).read_text())
        self.assertEqual(
            record["parameters"]["trailing_zeros"]["concatenated_parts"],
            [
                {"part": self.parts[0].name, "trimmed_seconds": 300.0},
                {"part": self.parts[1].name, "trimmed_seconds": 100.0},
            ],
        )


if __name__ == "__main__":
    unittest.main()
