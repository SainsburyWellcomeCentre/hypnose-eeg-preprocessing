"""Combine multiple recording parts from the same session into one timeline.

Long EEG sessions may be split into several acquisition files. This script finds
sessions containing multiple parts, checks that their channel layouts are
compatible, concatenates them in filename or explicitly supplied order, and adds
annotations at every join so downstream analyses can identify the boundaries.
It writes a combined recording and a CSV manifest describing successes, skips,
and failures. Existing outputs are preserved unless overwrite is requested.

Before joining, each part is cut short of a run at its end in which every
channel holds 0, lasting at least `preprocessing.concatenate.trailing_zeros_min_s`
(`hypnose_eeg.utils.trailing_zeros`). Some exports run on for days after their
signal stops. A tail running past the next part's start had made that part
overlap, and the overlap was clipped to no gap, which placed the next part days
late. Without the tails, the parts' start times place them correctly, and only
the parts' real data is loaded. Each trimmed part is marked in the output with
a zero-duration `CONCAT_PART_TRAILING_ZEROS_TRIMMED <seconds>s <part>`
annotation, and the manifest lists every part's trim. `--keep-trailing-zeros`,
or `trim_trailing_zeros: false`, keeps the tails.
"""

from __future__ import annotations

import argparse
import gc
import re
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from hypnose_eeg.io.repository_paths import get_derivatives_root, get_rawdata_root
from hypnose_eeg.io.mne_io import export_raw_edf, import_mne
from hypnose_eeg.io.output_paths import save_csv_rows
from hypnose_eeg.utils.config import coalesce, load_config, nested_get
from hypnose_eeg.utils.recording_selection import DEFAULT_TRIMMED_SUFFIX, find_session_dirs
from hypnose_eeg.utils.trailing_zeros import (
    DEFAULT_TRAILING_ZEROS_MIN_S,
    concat_part_description,
    trim_trailing_zeros,
)

# Parts that still overlap by more than this, once their zero tails are cut
# off, are reported: their clocks or files disagree.
OVERLAP_WARNING_S = 1.0


@dataclass(frozen=True)
class ConcatenationResult:
    session_path: str
    edf_output_path: str
    n_recordings: int
    status: str
    recordings: list[str]
    boundary_markers: list[str]
    n_channels: int | None = None
    sample_rate_hz: float | None = None
    n_samples: int | None = None
    duration_seconds: float | None = None
    gap_seconds: list[float] | None = None
    trailing_zeros_trimmed_seconds: list[float] | None = None
    existing_outputs: list[str] | None = None
    error: str | None = None


class EdfSessionConcatenator:
    """Concatenate session folders that contain multiple EDF recordings.

    `trailing_zeros_min_s` is the shortest all-zero tail cut off each part
    before joining; None keeps every tail.
    """

    def __init__(
        self,
        source_dir: str | Path,
        sink_dir: str | Path | None = None,
        edf_pattern: str = "**/*.edf",
        overwrite: bool = False,
        trimmed_suffix: str = DEFAULT_TRIMMED_SUFFIX,
        trailing_zeros_min_s: float | None = DEFAULT_TRAILING_ZEROS_MIN_S,
    ) -> None:
        self.source_dir = Path(source_dir)
        self.sink_dir = Path(sink_dir) if sink_dir is not None else None
        self.edf_pattern = edf_pattern
        self.overwrite = overwrite
        self.trailing_zeros_min_s = trailing_zeros_min_s
        # Matches trim_duplicate_channels.py's preprocessing.trim_channels.output_suffix
        # so a trimmed recording is preferred here under whatever suffix that step used.
        self.trimmed_suffix = trimmed_suffix.lower()

    def find_multi_recording_sessions(self) -> dict[Path, list[Path]]:
        if not self.source_dir.exists():
            raise FileNotFoundError(f"Source directory not found: {self.source_dir.resolve()}")

        recording_files = sorted(
            path
            for path in self.source_dir.glob(self.edf_pattern)
            if "_recording" in path.name
            and "_recording-concat" not in path.name
            and path.suffix.lower() == ".edf"
        )

        sessions: dict[Path, list[Path]] = {}
        for edf_path in recording_files:
            sessions.setdefault(edf_path.parent, []).append(edf_path)

        selected_sessions = {}
        for session_dir, files in sessions.items():
            selected_files = self._prefer_trimmed_recordings(files)
            if len(selected_files) > 1:
                selected_sessions[session_dir] = selected_files

        return selected_sessions

    def _prefer_trimmed_recordings(self, files: list[Path]) -> list[Path]:
        files_by_recording: dict[str, list[Path]] = {}
        for file in files:
            files_by_recording.setdefault(self._recording_key(file), []).append(file)

        selected = []
        for recording_files in files_by_recording.values():
            trimmed_files = [
                file
                for file in recording_files
                if file.stem.lower().endswith(self.trimmed_suffix)
            ]
            selected.append(sorted(trimmed_files or recording_files)[0])

        return sorted(selected)

    def _recording_key(self, file: Path) -> str:
        stem = file.stem
        if stem.lower().endswith(self.trimmed_suffix):
            return stem[: -len(self.trimmed_suffix)]
        return stem

    def select_session_recordings(
        self,
        session_dir: str | Path,
        recording_selectors: list[str],
    ) -> tuple[Path, list[Path]]:
        resolved_session_dir = self._resolve_session_dir(session_dir)
        available_files = sorted(
            path
            for path in resolved_session_dir.glob("*.edf")
            if path.is_file()
            and "_recording" in path.name
            and "_recording-concat" not in path.name
            and path.suffix.lower() == ".edf"
        )

        selected_files = [
            self._select_recording(resolved_session_dir, available_files, selector)
            for selector in recording_selectors
        ]
        if len(selected_files) < 2:
            raise ValueError("Select at least two EDF recordings to concatenate.")

        return resolved_session_dir, selected_files

    def preview_selected(
        self,
        session_dir: str | Path,
        recording_selectors: list[str],
    ) -> ConcatenationResult:
        resolved_session_dir, files = self.select_session_recordings(session_dir, recording_selectors)
        relative_session_dir = resolved_session_dir.relative_to(self.source_dir)
        edf_output_path = self.output_path(resolved_session_dir, files)
        return ConcatenationResult(
            session_path=str(relative_session_dir),
            edf_output_path=str(edf_output_path),
            n_recordings=len(files),
            recordings=[file.name for file in files],
            boundary_markers=self._boundary_marker_descriptions(files),
            status="dry_run",
        )

    def concatenate_selected(
        self,
        session_dir: str | Path,
        recording_selectors: list[str],
    ) -> ConcatenationResult:
        resolved_session_dir, files = self.select_session_recordings(session_dir, recording_selectors)
        return self.concatenate_session(resolved_session_dir, files, sort_files=False)

    def _resolve_session_dir(self, session_dir: str | Path) -> Path:
        path = Path(session_dir)
        if not path.is_absolute():
            path = self.source_dir / path
        if not path.exists():
            raise FileNotFoundError(f"Session directory not found: {path}")
        if not path.is_dir():
            raise NotADirectoryError(f"Session path is not a directory: {path}")
        try:
            path.relative_to(self.source_dir)
            return path
        except ValueError:
            pass

        try:
            relative_path = path.resolve().relative_to(self.source_dir.resolve())
        except ValueError as exc:
            raise ValueError(f"Session directory must be inside source_dir: {self.source_dir}") from exc
        return self.source_dir / relative_path

    def _select_recording(
        self,
        session_dir: Path,
        available_files: list[Path],
        selector: str,
    ) -> Path:
        selector_path = Path(selector)
        if selector_path.suffix.lower() == ".edf":
            exact_path = session_dir / selector_path
            if exact_path.exists() and exact_path.is_file():
                return exact_path
            raise FileNotFoundError(f"Selected EDF not found in session: {selector}")

        recording_key_matches = [
            file
            for file in available_files
            if self._recording_key(file) == selector
        ]
        if recording_key_matches:
            return self._prefer_trimmed_recordings(recording_key_matches)[0]

        exact_stem_matches = [
            file
            for file in available_files
            if file.stem == selector
        ]
        if exact_stem_matches:
            return self._prefer_trimmed_recordings(exact_stem_matches)[0]

        raise FileNotFoundError(f"Selected recording not found in session: {selector}")

    def output_path(self, session_dir: Path, files: list[Path]) -> Path:
        output_dir = session_dir
        if self.sink_dir is not None:
            relative_session_dir = session_dir.relative_to(self.source_dir)
            output_dir = self.sink_dir / relative_session_dir

        base_name = self._concatenated_base_name(files)
        return output_dir / f"{base_name}.edf"

    def concatenate_session(
        self,
        session_dir: Path,
        files: list[Path],
        sort_files: bool = True,
    ) -> ConcatenationResult:
        mne = import_mne()

        files = sorted(files) if sort_files else list(files)
        relative_session_dir = session_dir.relative_to(self.source_dir)
        edf_output_path = self.output_path(session_dir, files)
        boundary_markers = self._boundary_marker_descriptions(files)

        if not self.overwrite and edf_output_path.exists():
            return ConcatenationResult(
                session_path=str(relative_session_dir),
                edf_output_path=str(edf_output_path),
                n_recordings=len(files),
                recordings=[file.name for file in files],
                boundary_markers=boundary_markers,
                status="skipped_exists",
                existing_outputs=[str(edf_output_path)],
            )

        raws = [
            mne.io.read_raw_edf(file, preload=False, infer_types=True, verbose=True)
            for file in files
        ]
        info_error = self._raw_info_mismatch(raws, files)
        if info_error is not None:
            return ConcatenationResult(
                session_path=str(relative_session_dir),
                edf_output_path=str(edf_output_path),
                n_recordings=len(files),
                recordings=[file.name for file in files],
                boundary_markers=boundary_markers,
                status="failed_info_mismatch",
                error=info_error,
            )

        trimmed_seconds = [self._trim_trailing_zeros(raw, file) for raw, file in zip(raws, files)]
        gaps_seconds = self._gaps_seconds(raws, files)
        boundary_onsets = self._boundary_onsets(raws, gaps_seconds)
        concatenated = self._build_concatenated_raw(mne, raws, gaps_seconds)
        self._add_boundary_annotations(concatenated, boundary_onsets, boundary_markers)
        self._add_trim_annotations(
            concatenated, raws, files, [0.0, *boundary_onsets], trimmed_seconds
        )

        edf_output_path.parent.mkdir(parents=True, exist_ok=True)
        self._export_raw_edf(concatenated, edf_output_path)
        gc.collect()

        result = ConcatenationResult(
            session_path=str(relative_session_dir),
            edf_output_path=str(edf_output_path),
            n_recordings=len(files),
            recordings=[file.name for file in files],
            boundary_markers=boundary_markers,
            n_channels=len(concatenated.ch_names),
            sample_rate_hz=float(concatenated.info["sfreq"]),
            n_samples=concatenated.n_times,
            duration_seconds=concatenated.n_times / float(concatenated.info["sfreq"]),
            gap_seconds=gaps_seconds,
            trailing_zeros_trimmed_seconds=trimmed_seconds,
            status="written",
        )
        del concatenated, raws
        gc.collect()
        return result

    def concatenate_all(self) -> list[ConcatenationResult]:
        sessions = self.find_multi_recording_sessions()
        results = []

        for session_dir, files in sorted(sessions.items(), key=lambda item: str(item[0])):
            try:
                results.append(self.concatenate_session(session_dir, files))
            except MemoryError:
                raise  # the batch skips the whole session (pipeline/run.py)
            except Exception as exc:
                results.append(self._failed_result(session_dir, files, exc))

        return results

    def concatenate_first(self) -> ConcatenationResult:
        sessions = self.find_multi_recording_sessions()
        if not sessions:
            raise RuntimeError("No multi-recording EDF sessions found.")

        session_dir, files = next(iter(sorted(sessions.items(), key=lambda item: str(item[0]))))
        return self.concatenate_session(session_dir, files)

    def preview(self) -> list[ConcatenationResult]:
        sessions = self.find_multi_recording_sessions()
        results = []

        for session_dir, files in sorted(sessions.items(), key=lambda item: str(item[0])):
            files = sorted(files)
            relative_session_dir = session_dir.relative_to(self.source_dir)
            edf_output_path = self.output_path(session_dir, files)
            results.append(
                ConcatenationResult(
                    session_path=str(relative_session_dir),
                    edf_output_path=str(edf_output_path),
                    n_recordings=len(files),
                    recordings=[file.name for file in files],
                    boundary_markers=self._boundary_marker_descriptions(files),
                    status="dry_run",
                )
            )

        return results

    def write_manifest(self, results: Iterable[ConcatenationResult], manifest_path: str | Path) -> Path:
        rows = [_result_to_row(result) for result in results]
        fieldnames = [
            "session_path",
            "edf_output_path",
            "n_recordings",
            "status",
            "recordings",
            "boundary_markers",
            "n_channels",
            "sample_rate_hz",
            "n_samples",
            "duration_seconds",
            "gap_seconds",
            "trailing_zeros_trimmed_seconds",
            "existing_outputs",
            "error",
        ]
        return save_csv_rows(rows, fieldnames, manifest_path)

    def _concatenated_base_name(self, files: list[Path]) -> str:
        first_stem = files[0].stem
        match = re.match(r"(?P<prefix>.+?)_recording.*$", first_stem)
        if match:
            return f"{match.group('prefix')}_recording-concat"
        return f"{first_stem}_concat"

    def _boundary_marker_descriptions(self, files: list[Path]) -> list[str]:
        return [
            f"CONCAT_BOUNDARY {previous.name} -> {current.name}"
            for previous, current in zip(files, files[1:])
        ]

    def _trim_trailing_zeros(self, raw: Any, file: Path) -> float:
        """Cut the unloaded part `raw` short of its zero tail; the seconds cut."""
        n_times = raw.n_times
        kept = trim_trailing_zeros(raw, self.trailing_zeros_min_s, file.name)
        return (n_times - kept) / float(raw.info["sfreq"])

    def _gaps_seconds(self, raws: list[Any], files: list[Path] | None = None) -> list[float]:
        names = [file.name for file in files] if files is not None else [None] * len(raws)
        return [
            self._gap_seconds(previous_raw, current_raw, previous_name, current_name)
            for previous_raw, current_raw, previous_name, current_name in zip(
                raws, raws[1:], names, names[1:]
            )
        ]

    def _gap_seconds(
        self,
        previous_raw: Any,
        current_raw: Any,
        previous_name: str | None = None,
        current_name: str | None = None,
    ) -> float:
        previous_meas_date = previous_raw.info.get("meas_date")
        current_meas_date = current_raw.info.get("meas_date")
        if previous_meas_date is None or current_meas_date is None:
            return 0.0

        previous_end = previous_meas_date + timedelta(
            seconds=previous_raw.n_times / float(previous_raw.info["sfreq"])
        )
        gap_seconds = (current_meas_date - previous_end).total_seconds()
        if gap_seconds < -OVERLAP_WARNING_S:
            print(
                f"WARNING: {current_name or 'a part'} starts {-gap_seconds:.1f} s before "
                f"{previous_name or 'the part before it'} ends; it is placed straight "
                "after it, so its times are late by that much."
            )
        return max(gap_seconds, 0.0)

    def _build_concatenated_raw(
        self,
        mne: Any,
        raws: list[Any],
        gaps_seconds: list[float],
    ) -> Any:
        # mne.concatenate_raws() requires every raw to be the same concrete
        # type (mne/io/base.py:_check_raw_compatibility), so a RawArray gap
        # filler can't be spliced between RawEDF segments that way. Building
        # the padded array by hand and wrapping it once in a single RawArray
        # sidesteps that check while still landing on the same laziness
        # tradeoff: raw.export() already calls raw.get_data() internally, so
        # materialising the data here doesn't add peak memory usage.
        sfreq = float(raws[0].info["sfreq"])
        n_channels = len(raws[0].ch_names)
        last_index = len(raws) - 1

        segments_data = [raws[0].get_data()]
        join_sample_onsets: list[int] = []
        gap_annotations: list[tuple[float, float, str]] = []
        elapsed_samples = raws[0].n_times

        for index, (raw, gap_seconds) in enumerate(zip(raws[1:], gaps_seconds), start=1):
            n_gap_samples = int(round(gap_seconds * sfreq))
            if n_gap_samples > 0:
                join_sample_onsets.append(elapsed_samples)
                gap_annotations.append(
                    (
                        elapsed_samples / sfreq,
                        n_gap_samples / sfreq,
                        self._gap_annotation_description(gap_seconds),
                    )
                )
                segments_data.append(np.zeros((n_channels, n_gap_samples)))
                elapsed_samples += n_gap_samples
                join_sample_onsets.append(elapsed_samples)

            segments_data.append(raw.get_data())
            elapsed_samples += raw.n_times
            if index != last_index:
                join_sample_onsets.append(elapsed_samples)

        full_data = np.concatenate(segments_data, axis=1)
        concatenated = mne.io.RawArray(full_data, raws[0].info.copy(), verbose=False)

        for sample_onset in join_sample_onsets:
            onset = sample_onset / sfreq
            concatenated.annotations.append(onset, 0.0, "BAD boundary")
            concatenated.annotations.append(onset, 0.0, "EDGE boundary")

        for onset, duration, description in gap_annotations:
            concatenated.annotations.append(onset, duration, description)

        return concatenated

    def _gap_annotation_description(self, gap_seconds: float) -> str:
        return f"BAD_ACQ_SKIP_CONCAT_GAP {gap_seconds:.3f}s"

    def _boundary_onsets(self, raws: list[Any], gaps_seconds: list[float]) -> list[float]:
        onsets = []
        elapsed = 0.0

        for raw, gap_seconds in zip(raws[:-1], gaps_seconds):
            elapsed += raw.n_times / float(raw.info["sfreq"])
            elapsed += gap_seconds
            onsets.append(elapsed)

        return onsets

    def _add_boundary_annotations(
        self,
        raw: Any,
        boundary_onsets: list[float],
        boundary_markers: list[str],
    ) -> None:
        for onset, description in zip(boundary_onsets, boundary_markers):
            raw.annotations.append(
                onset=onset,
                duration=0.0,
                description=description,
            )

    def _add_trim_annotations(
        self,
        raw: Any,
        parts: list[Any],
        files: list[Path],
        part_onsets: list[float],
        trimmed_seconds: list[float],
    ) -> None:
        """Mark each part cut short of a zero tail, in the part's last kept second
        (an onset at the very end of the recording would fall outside it)."""
        for part, file, onset, seconds in zip(parts, files, part_onsets, trimmed_seconds):
            if seconds:
                end = onset + part.n_times / float(part.info["sfreq"])
                raw.annotations.append(
                    onset=max(onset, end - 1.0),
                    duration=0.0,
                    description=concat_part_description(seconds, file.name),
                )

    def _export_raw_edf(self, raw: Any, output_path: Path) -> None:
        export_raw_edf(raw, output_path, overwrite=self.overwrite)

    def _raw_info_mismatch(self, raws: list[Any], files: list[Path]) -> str | None:
        if not raws:
            return None

        reference = raws[0]
        problems = []

        for raw, file in zip(raws[1:], files[1:]):
            if raw.info["nchan"] != reference.info["nchan"]:
                problems.append(
                    f"{file.name} has {raw.info['nchan']} channels; "
                    f"{files[0].name} has {reference.info['nchan']} channels"
                )
                continue

            if raw.ch_names != reference.ch_names:
                missing = sorted(set(reference.ch_names) - set(raw.ch_names))
                extra = sorted(set(raw.ch_names) - set(reference.ch_names))
                problems.append(
                    f"{file.name} channel names/order differ from {files[0].name}; "
                    f"missing={missing}; extra={extra}"
                )

        return "; ".join(problems) if problems else None

    def _failed_result(self, session_dir: Path, files: list[Path], exc: Exception) -> ConcatenationResult:
        files = sorted(files)
        relative_session_dir = session_dir.relative_to(self.source_dir)
        edf_output_path = self.output_path(session_dir, files)
        return ConcatenationResult(
            session_path=str(relative_session_dir),
            edf_output_path=str(edf_output_path),
            n_recordings=len(files),
            recordings=[file.name for file in files],
            boundary_markers=self._boundary_marker_descriptions(files),
            status="failed",
            existing_outputs=[str(edf_output_path)] if edf_output_path.exists() else [],
            error=f"{type(exc).__name__}: {exc}",
        )


def _result_to_row(result: ConcatenationResult) -> dict[str, Any]:
    row = result.__dict__.copy()
    row["recordings"] = "|".join(result.recordings)
    row["boundary_markers"] = "|".join(result.boundary_markers)
    row["gap_seconds"] = "|".join(f"{gap:.3f}" for gap in result.gap_seconds or [])
    row["trailing_zeros_trimmed_seconds"] = "|".join(
        f"{seconds:.3f}" for seconds in result.trailing_zeros_trimmed_seconds or []
    )
    row["existing_outputs"] = "|".join(result.existing_outputs or [])
    row["error"] = result.error or ""
    return row


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Concatenate sessions that contain multiple EDF recording files."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="YAML config path. CLI values override config values.",
    )
    parser.add_argument("--source-dir", default=None, help="Mounted raw EDF root.")
    parser.add_argument(
        "--sink-dir",
        default=None,
        help=(
            "Optional output root. If omitted, concatenated files are written "
            "beside their source EDF files."
        ),
    )
    parser.add_argument("--edf-pattern", default=None, help="Glob used below source-dir.")
    parser.add_argument(
        "--session-dir",
        default=None,
        help=(
            "Session/ephys directory to concatenate within. May be absolute or "
            "relative to source-dir."
        ),
    )
    parser.add_argument(
        "--recordings",
        nargs="+",
        default=None,
        help=(
            "Explicit EDF filenames or stems to concatenate within --session-dir, "
            "in the order provided."
        ),
    )
    parser.add_argument(
        "--subject", "--subjid", dest="subject", default=None,
        help="Subject ID, for example 66 or sub-066. Restricts concatenation to one "
        "session's folder. Alternative to --edf-pattern/--session-dir.",
    )
    session_selector = parser.add_mutually_exclusive_group()
    session_selector.add_argument("--date", default=None, help="Session date: YYYYMMDD.")
    session_selector.add_argument(
        "--session", default=None, help="Session number, for example 1 or ses-1."
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    parser.add_argument(
        "--keep-trailing-zeros",
        action="store_true",
        help="Join whole parts, including a run at each part's end where every "
        "channel is 0 (cut off by default).",
    )
    parser.add_argument("--first", action="store_true", help="Concatenate only the first matching session.")
    parser.add_argument("--dry-run", action="store_true", help="Preview matching sessions without writing files.")
    parser.add_argument(
        "--manifest",
        default=None,
        help="CSV manifest path.",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)

    has_selector = args.subject is not None or args.date is not None or args.session is not None
    if has_selector and (args.edf_pattern is not None or args.session_dir is not None):
        parser.error(
            "--subject/--date/--session selectors cannot be combined with "
            "--edf-pattern or --session-dir/--recordings"
        )
    if args.subject is not None and args.date is None and args.session is None:
        parser.error("--subject requires either --date or --session")
    if (args.date is not None or args.session is not None) and args.subject is None:
        parser.error("--date/--session require --subject")

    source_dir = Path(
        coalesce(args.source_dir, nested_get(config, ("source", "uri")), get_rawdata_root())
    ).resolve(strict=False)
    sink_dir = coalesce(args.sink_dir, nested_get(config, ("preprocessing", "concatenate", "sink_dir")))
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
    manifest = coalesce(
        args.manifest,
        nested_get(config, ("preprocessing", "concatenate", "manifest")),
        get_derivatives_root() / "edf_concatenation_manifest.csv",
    )
    trimmed_suffix = str(
        coalesce(
            nested_get(config, ("preprocessing", "trim_channels", "output_suffix")),
            DEFAULT_TRIMMED_SUFFIX,
        )
    )

    concatenate_config = ("preprocessing", "concatenate")
    trim_zeros = not args.keep_trailing_zeros and coalesce(
        nested_get(config, (*concatenate_config, "trim_trailing_zeros")), True
    )
    concatenator = EdfSessionConcatenator(
        source_dir=source_dir,
        sink_dir=sink_dir,
        edf_pattern=edf_pattern,
        overwrite=args.overwrite,
        trimmed_suffix=trimmed_suffix,
        trailing_zeros_min_s=(
            float(
                coalesce(
                    nested_get(config, (*concatenate_config, "trailing_zeros_min_s")),
                    DEFAULT_TRAILING_ZEROS_MIN_S,
                )
            )
            if trim_zeros
            else None
        ),
    )

    if (args.session_dir is None) != (args.recordings is None):
        raise ValueError("--session-dir and --recordings must be used together.")

    if args.session_dir is not None and args.recordings is not None:
        if args.dry_run:
            results = [concatenator.preview_selected(args.session_dir, args.recordings)]
        else:
            results = [concatenator.concatenate_selected(args.session_dir, args.recordings)]
    elif args.dry_run:
        results = concatenator.preview()
    elif args.first:
        results = [concatenator.concatenate_first()]
    else:
        results = concatenator.concatenate_all()

    concatenator.write_manifest(results, manifest)
    for result in results:
        print(
            f"{result.status}: {result.session_path} "
            f"({result.n_recordings} recordings) -> {result.edf_output_path}"
        )


if __name__ == "__main__":
    main()
