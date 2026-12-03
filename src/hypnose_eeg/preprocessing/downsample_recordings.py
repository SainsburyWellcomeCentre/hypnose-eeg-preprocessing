"""Resample recordings for efficient downstream EEG analysis.

This script selects source recordings, preferring a session's concatenated file
when multiple parts are present, and resamples each signal to a configured target
frequency with MNE. For each recording under the shared subject/session layout, it
writes the MNE FIF recording under that session's `downsample` derivative folder
(rather than mirroring the source's raw modality folder, e.g. `ephys`), and records
processing status and signal metadata in a CSV manifest. Reducing the sample rate
lowers storage and computation while retaining frequencies below the new Nyquist
limit.

Resampling uses MNE's FFT method, padded to a length with no prime factor above
5 (`fast_fft_npad`) rather than MNE's default next power of two, which for a
recording just past one nearly doubles its working memory and time.

A run of samples at the end of the EDF in which every channel is exactly 0,
lasting at least `preprocessing.downsample.trailing_zeros_min_s`, is cut off
before the EDF is loaded (`hypnose_eeg.utils.trailing_zeros`): some exports
carry days of it after the signal stops. The FIF is marked with a
`TRAILING_ZEROS_TRIMMED <seconds>s` annotation, which the integrity QC reports;
`--keep-trailing-zeros` or `trim_trailing_zeros: false` keeps the tail. Each
FIF written gets a `<fif stem>_provenance.json` sidecar recording the
resampling and any trim.

While the full-rate signal is in memory it also records what later steps would
otherwise read the whole EDF again for -- the clipping check's edge fractions,
and the integrity check's duration, annotations and constant/non-finite runs --
as `<edf stem>_source-summary.npz` beside the FIF
(`hypnose_eeg.io.source_summary`). `--no-source-summary`, or
`preprocessing.downsample.source_summary: false`, turns that off.
"""

from __future__ import annotations

import argparse
import gc
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, log2
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

from hypnose_helpers.io.layout import parse_session_dirname, parse_subject_dirname
from scipy import fft

from hypnose_eeg.io.repository_paths import get_derivatives_root, get_rawdata_root
from hypnose_eeg.io.mne_io import default_channel_labels, import_mne, set_configured_channel_types
from hypnose_eeg.io.output_layout import output_dir_name
from hypnose_eeg.io.output_paths import save_csv_rows
from hypnose_eeg.io.source_summary import (
    SourceSummary,
    edf_identity,
    make_source_summary,
    source_summary_path,
)
from hypnose_eeg.preprocessing.detect_artifacts import source_edge_fractions
from hypnose_eeg.qc.recording_integrity import signal_gap_samples
from hypnose_eeg.qc.thresholds import QCThresholds, default_qc_thresholds
from hypnose_eeg.utils.config import (
    DEFAULT_ARTIFACT_DETECTION_CONFIG_PATH,
    DEFAULT_PREPROCESSING_CONFIG_PATH,
    coalesce,
    load_config,
    nested_get,
)
from hypnose_eeg.utils.epochs import choose_chunk_epochs
from hypnose_eeg.utils.provenance import write_provenance
from hypnose_eeg.utils.recording_selection import find_session_dirs, group_and_prefer_concatenated_recordings
from hypnose_eeg.utils.trailing_zeros import (
    DEFAULT_TRAILING_ZEROS_MIN_S,
    concat_part_trims,
    mark_trimmed,
    trim_trailing_zeros,
)



def fast_fft_npad(n_times: int, ratio: float) -> int | Literal["auto"]:
    """The `npad` for MNE's FFT resampling that keeps both transforms fast and short.

    MNE's `npad="auto"` pads each channel to the next power of two: up to twice
    its length, and its memory and time grow with that length. Any length with
    no prime factor above 5 transforms as fast, and one lies within a fraction
    of a percent of the data. This returns MNE's per-end padding (it pads both
    ends equally, so the padded length keeps the parity of `n_times`) for the
    shortest such length that leaves at least MNE's own minimum padding --
    or one at most 1 % longer whose resampled length (`length * ratio`) is a
    whole number of that kind too, so the inverse transform is fast as well.
    `"auto"` when no length shorter than MNE's power of two qualifies.

    Only the frequency grid of the resampler's brick-wall filter changes: on a
    194 h, 512 Hz recording, band power below 55 Hz matched `npad="auto"` to
    1e-7 % per 4 s epoch, while time and peak memory fell by about 40 % and 33 %.
    """
    n_times = int(n_times)  # a numpy integer would leak into the provenance JSON as text
    min_length = n_times + min(n_times // 8, 100) * 2  # MNE's own minimum padding
    auto_length = 2 ** ceil(log2(min_length))
    fraction = Fraction(ratio).limit_denominator(10_000)
    shortest = None
    length = fft.next_fast_len(min_length, real=True)
    while length < auto_length and (shortest is None or length <= shortest * 1.01):
        if (length - n_times) % 2 == 0:
            shortest = length if shortest is None else shortest
            inverse, remainder = divmod(length * fraction.numerator, fraction.denominator)
            if not remainder and fft.next_fast_len(inverse, real=True) == inverse:
                return (length - n_times) // 2
        length = fft.next_fast_len(length + 1, real=True)
    return "auto" if shortest is None else (shortest - n_times) // 2


@dataclass(frozen=True)
class SourceSummarySettings:
    """The later steps' settings a source summary is computed for."""

    epoch_seconds: float
    chunk_memory_mb: float
    chunk_working_array_factor: int
    max_chunk_epochs: int
    min_gap_s: float
    gap_scan_chunk_seconds: float

    @classmethod
    def from_configs(
        cls,
        artifact_config: str | Path = DEFAULT_ARTIFACT_DETECTION_CONFIG_PATH,
        qc_thresholds: QCThresholds | None = None,
    ) -> "SourceSummarySettings":
        """Epoching from the artifact config, gap settings from the QC config."""
        config = load_config(artifact_config)
        detection = ("artifact_detection",)
        thresholds = qc_thresholds or default_qc_thresholds()
        return cls(
            epoch_seconds=float(nested_get(config, (*detection, "epoch_seconds"))),
            chunk_memory_mb=float(nested_get(config, (*detection, "chunking", "target_memory_mb"))),
            chunk_working_array_factor=int(
                nested_get(config, (*detection, "chunking", "working_array_factor"))
            ),
            max_chunk_epochs=int(nested_get(config, (*detection, "chunking", "max_chunk_epochs"))),
            min_gap_s=thresholds.min_gap_s,
            gap_scan_chunk_seconds=thresholds.gap_scan_chunk_seconds,
        )


@dataclass(frozen=True)
class DownsampleResult:
    source_path: str
    output_path: str
    status: str
    original_sample_rate_hz: float | None = None
    target_sample_rate_hz: float | None = None
    n_channels: int | None = None
    n_samples: int | None = None
    duration_seconds: float | None = None
    trailing_zeros_trimmed_s: float | None = None
    source_summary_path: str | None = None
    error: str | None = None


class EdfDownsampler:
    """Downsample EDF recordings and save MNE FIF files under derivatives.

    `trailing_zeros_min_s` is the shortest all-zero tail cut off before
    downsampling; None keeps every tail.
    """

    def __init__(
        self,
        source_dir: str | Path,
        sink_dir: str | Path,
        target_sample_rate_hz: float,
        edf_pattern: str = "**/*.edf",
        overwrite: bool = False,
        source_summary: SourceSummarySettings | None = None,
        trailing_zeros_min_s: float | None = DEFAULT_TRAILING_ZEROS_MIN_S,
    ) -> None:
        self.source_dir = Path(source_dir)
        self.sink_dir = Path(sink_dir)
        self.target_sample_rate_hz = float(target_sample_rate_hz)
        self.edf_pattern = edf_pattern
        self.overwrite = overwrite
        self.source_summary = source_summary
        self.trailing_zeros_min_s = trailing_zeros_min_s

    def find_edf_files(self) -> list[Path]:
        if not self.source_dir.exists():
            raise FileNotFoundError(f"Source directory not found: {self.source_dir.resolve()}")
        if not self.source_dir.is_dir():
            raise NotADirectoryError(f"Source path is not a directory: {self.source_dir.resolve()}")

        edf_files = sorted(
            path
            for path in self.source_dir.glob(self.edf_pattern)
            if path.is_file() and path.suffix.lower() == ".edf"
        )
        return self._prefer_concatenated_recordings(edf_files)

    def _prefer_concatenated_recordings(self, edf_files: list[Path]) -> list[Path]:
        return group_and_prefer_concatenated_recordings(edf_files)

    def output_path(self, edf_path: Path) -> Path:
        relative_path = edf_path.relative_to(self.source_dir)
        session_relative_dir = self._session_relative_dir(relative_path)
        output_name = f"{edf_path.stem}_resampled-{self._sample_rate_label()}hz_raw.fif"
        return self.sink_dir / session_relative_dir / output_dir_name("downsample") / output_name

    def _session_relative_dir(self, relative_path: Path) -> Path:
        """The recording's subject/session folder, dropping its raw modality folder.

        Falls back to the full parent path when a recording does not sit inside the
        shared `sub-XXX/ses-YYY_date-.../<modality>/` layout, so ad hoc source
        directories still resolve to somewhere sensible.
        """
        parts = relative_path.parts
        if (
            len(parts) >= 3
            and parse_subject_dirname(parts[0]) is not None
            and parse_session_dirname(parts[1]) is not None
        ):
            return Path(*parts[:2])
        return relative_path.parent

    def preview(self) -> list[DownsampleResult]:
        return [
            DownsampleResult(
                source_path=str(edf_path.relative_to(self.source_dir)),
                output_path=str(self.output_path(edf_path)),
                status="dry_run",
                target_sample_rate_hz=self.target_sample_rate_hz,
            )
            for edf_path in self.find_edf_files()
        ]

    def downsample_file(self, edf_path: Path) -> DownsampleResult:
        mne = import_mne()
        edf_path = Path(edf_path)
        output_path = self.output_path(edf_path)
        relative_source_path = edf_path.relative_to(self.source_dir)

        if output_path.exists() and not self.overwrite:
            return DownsampleResult(
                source_path=str(relative_source_path),
                output_path=str(output_path),
                status="skipped_exists",
                target_sample_rate_hz=self.target_sample_rate_hz,
            )

        identity = edf_identity(edf_path)
        raw = mne.io.read_raw_edf(edf_path, preload=False, infer_types=True, verbose=True)
        set_configured_channel_types(raw, default_channel_labels())
        original_sample_rate_hz = float(raw.info["sfreq"])
        edf_n_times = int(raw.n_times)
        kept_n_times = trim_trailing_zeros(raw, self.trailing_zeros_min_s, edf_path.name)
        trimmed_s = (edf_n_times - kept_n_times) / original_sample_rate_hz
        raw.load_data()
        summary = (
            self._summarise_source(raw, edf_path, output_path, identity, edf_n_times)
            if self.source_summary is not None
            else None
        )

        npad = None
        if original_sample_rate_hz != self.target_sample_rate_hz:
            npad = fast_fft_npad(
                raw.n_times, self.target_sample_rate_hz / original_sample_rate_hz
            )
            raw.resample(self.target_sample_rate_hz, npad=npad)
        if trimmed_s:
            mark_trimmed(raw, trimmed_s)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        raw.save(output_path, overwrite=self.overwrite)
        if summary is not None:
            print(f"Saved source summary: {summary.write()}")

        result = DownsampleResult(
            source_path=str(relative_source_path),
            output_path=str(output_path),
            status="written",
            original_sample_rate_hz=original_sample_rate_hz,
            target_sample_rate_hz=float(raw.info["sfreq"]),
            n_channels=len(raw.ch_names),
            n_samples=raw.n_times,
            duration_seconds=raw.n_times / float(raw.info["sfreq"]),
            trailing_zeros_trimmed_s=trimmed_s,
            source_summary_path=str(summary.path) if summary is not None else None,
        )
        write_provenance(
            "downsample",
            outputs=[output_path, *([summary.path] if summary is not None else [])],
            inputs={
                "edf_path": str(edf_path),
                "edf_size_bytes": identity[1],
                "edf_mtime_ns": identity[2],
            },
            parameters={
                "original_sample_rate_hz": original_sample_rate_hz,
                "target_sample_rate_hz": self.target_sample_rate_hz,
                "resample": None if npad is None else {
                    "method": "fft",
                    "npad": npad,
                    "padded_length": None if npad == "auto" else kept_n_times + 2 * npad,
                },
                "trailing_zeros": {
                    "trim": self.trailing_zeros_min_s is not None,
                    "min_seconds": self.trailing_zeros_min_s,
                    "edf_n_times": edf_n_times,
                    "kept_n_times": kept_n_times,
                    "trimmed_n_times": edf_n_times - kept_n_times,
                    "trimmed_seconds": trimmed_s,
                    # Tails concatenation cut off its parts, from the EDF's marks.
                    "concatenated_parts": [
                        {"part": part, "trimmed_seconds": seconds}
                        for _onset, seconds, part in concat_part_trims(
                            (annotation["onset"], annotation["duration"],
                             annotation["description"])
                            for annotation in raw.annotations
                        )
                    ],
                },
            },
        )
        del raw
        gc.collect()
        return result

    def _summarise_source(
        self,
        raw: Any,
        edf_path: Path,
        output_path: Path,
        identity: tuple[str, int, int],
        edf_n_times: int,
    ) -> SourceSummary | None:
        """What the later steps need from the full-rate EDF `raw` (preloaded),
        computed with their own functions so the values are the same; None,
        with a warning, if that fails -- they then read the EDF themselves.

        `raw` may have had its all-zero tail trimmed: the summary then records
        the whole EDF's length, `edf_n_times`, and the gaps and clipping of the
        part kept, as the later steps see only that part of the EDF."""
        settings = self.source_summary
        assert settings is not None
        try:
            mne = import_mne()
            sfreq = float(raw.info["sfreq"])
            eeg_channels = [
                raw.ch_names[index] for index in mne.pick_types(raw.info, eeg=True, exclude=[])
            ]
            chunk_epochs = choose_chunk_epochs(
                sfreq, settings.epoch_seconds, max(1, len(eeg_channels)),
                settings.chunk_memory_mb, settings.chunk_working_array_factor,
                settings.max_chunk_epochs,
            )
            return make_source_summary(
                source_summary_path(output_path, edf_path),
                identity,
                sfreq=sfreq,
                n_times=edf_n_times,
                meas_date=raw.info["meas_date"],
                annotations=(
                    (annotation["onset"], annotation["duration"], annotation["description"])
                    for annotation in raw.annotations
                ),
                edge_epoch_seconds=settings.epoch_seconds,
                edge_channels=eeg_channels,
                edge_fraction=source_edge_fractions(
                    raw, eeg_channels, settings.epoch_seconds, chunk_epochs
                ),
                gap_min_s=settings.min_gap_s,
                gap_samples=signal_gap_samples(
                    raw,
                    min_gap_s=settings.min_gap_s,
                    chunk_duration_s=settings.gap_scan_chunk_seconds,
                ),
            )
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - the summary only saves later reads
            print(
                f"WARNING: no source summary for {edf_path.name} "
                f"({type(exc).__name__}: {exc}); later steps will read the EDF."
            )
            return None

    def downsample_all(self) -> list[DownsampleResult]:
        results = []
        for edf_path in self.find_edf_files():
            try:
                results.append(self.downsample_file(edf_path))
            except MemoryError:
                raise  # the batch skips the whole session (pipeline/run.py)
            except Exception as exc:
                results.append(self._failed_result(edf_path, exc))
        return results

    def downsample_first(self) -> DownsampleResult:
        edf_files = self.find_edf_files()
        if not edf_files:
            raise RuntimeError("No EDF files found.")
        return self.downsample_file(edf_files[0])

    def write_manifest(self, results: Iterable[DownsampleResult], manifest_path: str | Path) -> Path:
        rows = [_result_to_row(result) for result in results]
        fieldnames = [
            "source_path",
            "output_path",
            "status",
            "original_sample_rate_hz",
            "target_sample_rate_hz",
            "n_channels",
            "n_samples",
            "duration_seconds",
            "trailing_zeros_trimmed_s",
            "source_summary_path",
            "error",
        ]
        return save_csv_rows(rows, fieldnames, manifest_path)

    def _failed_result(self, edf_path: Path, exc: Exception) -> DownsampleResult:
        return DownsampleResult(
            source_path=str(edf_path.relative_to(self.source_dir)),
            output_path=str(self.output_path(edf_path)),
            status="failed",
            target_sample_rate_hz=self.target_sample_rate_hz,
            error=f"{type(exc).__name__}: {exc}",
        )

    def _sample_rate_label(self) -> str:
        if self.target_sample_rate_hz.is_integer():
            return str(int(self.target_sample_rate_hz))
        return str(self.target_sample_rate_hz).replace(".", "p")


def _result_to_row(result: DownsampleResult) -> dict[str, Any]:
    row = result.__dict__.copy()
    row["error"] = result.error or ""
    return row


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Downsample EDF files and save FIF files under derivatives."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_PREPROCESSING_CONFIG_PATH),
        help=f"YAML config path (default: {DEFAULT_PREPROCESSING_CONFIG_PATH}). "
        "CLI values override config values.",
    )
    parser.add_argument("--source-dir", default=None, help="Mounted raw EDF root.")
    parser.add_argument("--sink-dir", default=None, help="Derivative output root.")
    parser.add_argument("--edf-pattern", default=None, help="Glob used below source-dir.")
    parser.add_argument(
        "--subject", "--subjid", dest="subject", default=None,
        help="Subject ID, for example 66 or sub-066. Restricts downsampling to one "
        "session. Alternative to --edf-pattern.",
    )
    session_selector = parser.add_mutually_exclusive_group()
    session_selector.add_argument("--date", default=None, help="Session date: YYYYMMDD.")
    session_selector.add_argument(
        "--session", default=None, help="Session number, for example 1 or ses-1."
    )
    parser.add_argument(
        "--target-sfreq",
        type=float,
        default=None,
        help="Target sample frequency in Hz.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing FIF outputs.")
    parser.add_argument(
        "--no-source-summary",
        action="store_true",
        help="Do not record the EDF's clipping fractions and gaps for later steps; "
        "they then read the full EDF again themselves.",
    )
    parser.add_argument(
        "--keep-trailing-zeros",
        action="store_true",
        help="Downsample the whole EDF, including a run at its end where every "
        "channel is 0 (cut off by default).",
    )
    parser.add_argument("--first", action="store_true", help="Downsample only the first matching EDF.")
    parser.add_argument("--dry-run", action="store_true", help="Preview matching EDF files without writing.")
    parser.add_argument(
        "--manifest",
        default=None,
        help="CSV manifest path.",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)

    has_selector = args.subject is not None or args.date is not None or args.session is not None
    if has_selector and args.edf_pattern is not None:
        parser.error("--edf-pattern cannot be combined with --subject/--date/--session selectors")
    if args.subject is not None and args.date is None and args.session is None:
        parser.error("--subject requires either --date or --session")
    if (args.date is not None or args.session is not None) and args.subject is None:
        parser.error("--date/--session require --subject")

    source_dir = Path(
        coalesce(args.source_dir, nested_get(config, ("source", "uri")), get_rawdata_root())
    ).resolve(strict=False)
    sink_dir = coalesce(args.sink_dir, nested_get(config, ("sink", "uri")), get_derivatives_root())
    if has_selector:
        session_dirs = find_session_dirs(
            source_dir, subject=args.subject, date=args.date, session=args.session
        )
        if len(session_dirs) != 1:
            parser.error(
                f"Selection matched {len(session_dirs)} sessions; "
                "narrow --date/--session to one"
            )
        relative_session = session_dirs[0].relative_to(source_dir).as_posix()
        edf_pattern = f"{relative_session}/**/*.edf"
    else:
        edf_pattern = coalesce(args.edf_pattern, nested_get(config, ("source", "glob")), "**/*.edf")
    configured_target_sfreq = coalesce(
        args.target_sfreq,
        nested_get(config, ("preprocessing", "downsample", "target_sfreq")),
    )
    if configured_target_sfreq is None:
        parser.error(
            "target sample frequency is required; set "
            "preprocessing.downsample.target_sfreq in the config or pass --target-sfreq"
        )
    target_sfreq = float(configured_target_sfreq)
    manifest = coalesce(
        args.manifest,
        nested_get(config, ("preprocessing", "downsample", "manifest")),
        get_derivatives_root() / "edf_downsample_manifest.csv",
    )
    output_format = str(
        coalesce(nested_get(config, ("preprocessing", "downsample", "output_format")), "fif")
    ).lower()
    if output_format != "fif":
        raise ValueError(f"Unsupported downsample output_format: {output_format!r}. Expected 'fif'.")

    downsample_config = ("preprocessing", "downsample")
    trim_zeros = not args.keep_trailing_zeros and coalesce(
        nested_get(config, (*downsample_config, "trim_trailing_zeros")), True
    )
    downsampler = EdfDownsampler(
        source_dir=source_dir,
        sink_dir=sink_dir,
        target_sample_rate_hz=target_sfreq,
        edf_pattern=edf_pattern,
        overwrite=args.overwrite,
        source_summary=(
            SourceSummarySettings.from_configs()
            if not args.no_source_summary
            and coalesce(nested_get(config, (*downsample_config, "source_summary")), True)
            else None
        ),
        trailing_zeros_min_s=(
            float(
                coalesce(
                    nested_get(config, (*downsample_config, "trailing_zeros_min_s")),
                    DEFAULT_TRAILING_ZEROS_MIN_S,
                )
            )
            if trim_zeros
            else None
        ),
    )

    if args.dry_run:
        results = downsampler.preview()
    elif args.first:
        results = [downsampler.downsample_first()]
    else:
        results = downsampler.downsample_all()

    downsampler.write_manifest(results, manifest)
    for result in results:
        print(f"{result.status}: {result.source_path} -> {result.output_path}")


if __name__ == "__main__":
    main()
