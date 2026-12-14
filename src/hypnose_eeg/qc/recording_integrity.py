"""Check raw EDF and derivative FIF durations and enumerate recording gaps.

The checker never preloads a complete recording. It opens the derivative FIF only
for its duration metadata, compares that duration directly with the source EDF,
then scans only the EDF signal in bounded chunks for constant/non-finite runs.
Gap-like EDF annotations are also included in the gap report.

When `downsample_recordings.py` left a source summary beside the FIF
(`hypnose_eeg.io.source_summary`), the EDF's duration, annotations and
constant/non-finite runs come from it instead, and the EDF is not opened: the
summary holds the same scan's results, made while downsampling had the EDF in
memory.

A FIF that downsampling cut an all-zero tail off is marked
`TRAILING_ZEROS_TRIMMED <seconds>s` (`hypnose_eeg.utils.trailing_zeros`). The
check then compares the FIF with the EDF less that tail
(`edf_fif_difference_s`), reports the tail as a `trailing_zeros_trimmed` gap
and in `edf_trailing_zeros_trimmed_s`, and scans only the rest of the EDF. A
concatenated EDF's parts that concatenation cut short of their zero tails
(`CONCAT_PART_TRAILING_ZEROS_TRIMMED`) are reported the same way: one zero-length `concat_part_zeros_trimmed` gap each
where the part's data stops, and their total in
`concat_parts_trailing_zeros_trimmed_s`. Trims send the recording to review once
together they reach `max_trimmed_percent` of the session.

`integrity_status` decides the status, here and in the QC summary's
`recording_integrity` section alike.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from hypnose_eeg.io.repository_paths import (
    get_derivatives_root,
    get_rawdata_root,
    resolve_data_roots,
)
from hypnose_eeg.io.mne_io import default_channel_labels, import_mne, set_configured_channel_types
from hypnose_eeg.io.source_summary import load_source_summary
from hypnose_eeg.io.output_paths import (
    quality_control_output_path,
    recording_output_name,
    save_csv_rows,
)
from hypnose_eeg.qc.thresholds import QCThresholds, default_qc_thresholds, load_qc_thresholds
from hypnose_eeg.utils.config import (
    DEFAULT_QUALITY_CONTROL_CONFIG_PATH,
    with_overrides,
)
from hypnose_eeg.utils.recording_selection import pair_recordings, select_recordings
from hypnose_eeg.utils.trailing_zeros import (
    concat_part_trims,
    drop_trimmed_tail,
    trimmed_seconds,
)


GAP_ANNOTATION_TERMS = ("gap", "boundary", "discontinu", "dropout", "missing")


@dataclass(frozen=True)
class Gap:
    source: str
    path: str
    kind: str
    start_s: float
    end_s: float
    duration_s: float
    start_time: str
    end_time: str
    detail: str


@dataclass(frozen=True)
class IntegrityResult:
    """One EDF/FIF pair. `edf_fif_difference_s` is the FIF's duration less the
    EDF's, after the all-zero tail downsampling trimmed
    (`edf_trailing_zeros_trimmed_s`) is taken off the EDF's."""

    recording: str
    edf_path: str
    fif_path: str
    edf_duration_s: float
    fif_duration_s: float
    edf_trailing_zeros_trimmed_s: float
    concat_parts_trailing_zeros_trimmed_s: float
    edf_fif_difference_s: float
    edf_gap_count: int
    edf_gap_total_s: float
    edf_gap_percent: float
    edf_longest_gap_s: float
    status: str


def _merge_intervals(
    intervals: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start_s, end_s in sorted(intervals):
        if merged and start_s <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_s))
        else:
            merged.append((start_s, end_s))
    return merged


def _true_runs(mask: np.ndarray, offset: int) -> list[tuple[int, int]]:
    if not mask.size:
        return []
    padded = np.concatenate(([False], mask, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1) + offset
    ends = np.flatnonzero(changes == -1) + offset
    return list(zip(starts.tolist(), ends.tolist()))


def signal_gap_samples(
    raw: Any, *, min_gap_s: float = 0.0, chunk_duration_s: float = 1800.0
) -> list[tuple[int, int]]:
    """Constant/non-finite runs in an MNE Raw lasting `min_gap_s` or longer, as
    merged `[start, end)` sample intervals, read in bounded chunks.

    A sample belongs to a run when it is non-finite on any EEG/EMG channel, or
    equal to its neighbour on either side on any of them; touching runs merge,
    so a merged run is a stretch of such samples. Only that stretch's start is
    carried between chunks, and a run is kept or dropped as it ends, so the
    countless one-sample repeats of quantised data are never collected.
    """
    sfreq = float(raw.info["sfreq"])
    n_times = int(raw.n_times)
    if n_times < 2:
        return []
    chunk_samples = max(2, int(round(chunk_duration_s * sfreq)))
    picks = [
        index
        for index, channel_type in enumerate(raw.get_channel_types())
        if channel_type in {"eeg", "emg"}
    ]
    if not picks:
        picks = list(range(len(raw.ch_names)))

    runs: list[tuple[int, int]] = []
    open_start: int | None = None

    def close(start: int, end: int) -> None:
        if (end - start) / sfreq >= min_gap_s:
            runs.append((start, end))

    for start in range(0, n_times, chunk_samples):
        stop = min(start + chunk_samples, n_times)
        # One sample of context each side, for the edges into this chunk.
        read_start, read_stop = max(0, start - 1), min(n_times, stop + 1)
        data = raw.get_data(picks=picks, start=read_start, stop=read_stop)
        in_run = np.any(~np.isfinite(data), axis=0)
        equal_edge = np.any(data[:, 1:] == data[:, :-1], axis=0)
        in_run[:-1] |= equal_edge
        in_run[1:] |= equal_edge
        in_run = in_run[start - read_start : stop - read_start]

        changes = np.diff(in_run.astype(np.int8))
        starts = (np.flatnonzero(changes == 1) + 1 + start).tolist()
        ends = (np.flatnonzero(changes == -1) + 1 + start).tolist()
        if in_run[0]:
            starts.insert(0, start)
        if in_run[-1]:
            ends.append(stop)
        if open_start is not None and not in_run[0]:
            close(open_start, start)  # the last chunk's run ended at its edge
            open_start = None
        for run_start, run_end in zip(starts, ends):
            if run_start == start and open_start is not None:
                run_start = open_start  # continues the run the last chunk ended in
                open_start = None
            if run_end == stop and stop < n_times:
                open_start = run_start  # may continue into the next chunk
            else:
                close(run_start, run_end)
    if open_start is not None:
        close(open_start, n_times)
    return runs


def gaps_at_least(
    sample_intervals: Iterable[tuple[int, int]], sfreq: float, min_gap_s: float
) -> list[tuple[float, float]]:
    """The `[start, end)` sample runs lasting `min_gap_s` or longer, in seconds."""
    return [
        (start / sfreq, end / sfreq)
        for start, end in sample_intervals
        if (end - start) / sfreq >= min_gap_s
    ]


def detect_signal_gaps(
    raw: Any,
    *,
    min_gap_s: float = 1.0,
    chunk_duration_s: float = 1800.0,
) -> list[tuple[float, float]]:
    """Find constant/non-finite runs in an MNE Raw without preloading it."""
    return gaps_at_least(
        signal_gap_samples(raw, min_gap_s=min_gap_s, chunk_duration_s=chunk_duration_s),
        float(raw.info["sfreq"]),
        min_gap_s,
    )


def _clock_time(meas_date: datetime | None, offset_s: float) -> str:
    if meas_date is None:
        return ""
    value = meas_date.replace(tzinfo=None) + timedelta(seconds=offset_s)
    return value.strftime("%Y%m%d %H:%M:%S.%f").rstrip("0").rstrip(".")


def collect_gaps(
    raw: Any,
    source: str,
    path: Path,
    *,
    min_gap_s: float,
    chunk_duration_s: float,
) -> list[Gap]:
    return build_gaps(
        source,
        path,
        detect_signal_gaps(raw, min_gap_s=min_gap_s, chunk_duration_s=chunk_duration_s),
        annotations=_annotation_tuples(raw),
        meas_date=raw.info.get("meas_date"),
    )


def _annotation_tuples(raw: Any) -> list[tuple[float, float, str]]:
    return [
        (float(annotation["onset"]), float(annotation["duration"]), str(annotation["description"]))
        for annotation in raw.annotations
    ]


def build_gaps(
    source: str,
    path: Path,
    signal_gaps: Iterable[tuple[float, float]],
    *,
    annotations: Iterable[tuple[float, float, str]],
    meas_date: datetime | None,
) -> list[Gap]:
    """Gap records from signal runs in seconds and `(onset, duration, description)`
    annotations, keeping only the annotations that describe a gap."""
    gaps: list[Gap] = []
    for start_s, end_s in signal_gaps:
        gaps.append(
            Gap(
                source=source,
                path=str(path),
                kind="constant_or_nonfinite_signal",
                start_s=start_s,
                end_s=end_s,
                duration_s=end_s - start_s,
                start_time=_clock_time(meas_date, start_s),
                end_time=_clock_time(meas_date, end_s),
                detail="One or more EEG/EMG channels were constant or non-finite.",
            )
        )

    for start_s, duration_s, description in annotations:
        for _onset, trimmed_s, part in concat_part_trims([(start_s, duration_s, description)]):
            gaps.append(
                Gap(
                    source=source,
                    path=str(path),
                    kind="concat_part_zeros_trimmed",
                    start_s=start_s,
                    end_s=start_s,
                    duration_s=0.0,
                    start_time=_clock_time(meas_date, start_s),
                    end_time=_clock_time(meas_date, start_s),
                    detail=f"{part}: its last {trimmed_s / 3600:.2f} h ({trimmed_s:.1f}s) "
                    "held 0 on every channel and were cut off before concatenation.",
                )
            )
        if not any(term in description.lower() for term in GAP_ANNOTATION_TERMS):
            continue
        end_s = start_s + duration_s
        gaps.append(
            Gap(
                source=source,
                path=str(path),
                kind="annotation",
                start_s=start_s,
                end_s=end_s,
                duration_s=duration_s,
                start_time=_clock_time(meas_date, start_s),
                end_time=_clock_time(meas_date, end_s),
                detail=description,
            )
        )
    return sorted(gaps, key=lambda gap: (gap.start_s, gap.kind))


def trailing_zeros_gap(
    path: Path, edf_duration_s: float, trimmed_s: float, meas_date: datetime | None
) -> Gap:
    """The EDF's all-zero tail that downsampling left out of the FIF."""
    start_s = edf_duration_s - trimmed_s
    return Gap(
        source="edf",
        path=str(path),
        kind="trailing_zeros_trimmed",
        start_s=start_s,
        end_s=edf_duration_s,
        duration_s=trimmed_s,
        start_time=_clock_time(meas_date, start_s),
        end_time=_clock_time(meas_date, edf_duration_s),
        detail="Every channel holds 0 (within 0.1 uV) from here to the end of "
        "the EDF; trimmed from the FIF when downsampling.",
    )


def trimmed_percent(integrity: IntegrityResult) -> float:
    """The all-zero tails trimmed by downsampling and by concatenation, as a
    percent of the whole session: the EDF plus the parts' trimmed tails, which
    the concatenated EDF no longer holds."""
    trimmed_s = (
        integrity.edf_trailing_zeros_trimmed_s
        + integrity.concat_parts_trailing_zeros_trimmed_s
    )
    session_s = integrity.edf_duration_s + integrity.concat_parts_trailing_zeros_trimmed_s
    return 100.0 * trimmed_s / session_s if session_s else 0.0


def integrity_status(
    integrity: IntegrityResult,
    *,
    duration_tolerance_s: float,
    max_gap_percent: float,
    max_longest_gap_s: float,
    max_trimmed_percent: float,
) -> str:
    """`review` when any of these holds, else `pass`:

    - the FIF's duration differs from the EDF's (less any trimmed all-zero
      tail) by more than `duration_tolerance_s`;
    - the all-zero tails trimmed by downsampling, or by concatenation for the
      EDF's parts, add up to at least `max_trimmed_percent` of the session
      (`trimmed_percent`);
    - the EDF's merged gaps cover at least `max_gap_percent` of it, or the
      longest one is over `max_longest_gap_s`.

    Never `fail`: the session's outputs are kept and the findings are left in
    the summary for a person to judge. `integrity.status` itself is ignored."""
    duration_mismatch = abs(integrity.edf_fif_difference_s) > duration_tolerance_s
    trimmed = trimmed_percent(integrity) >= max_trimmed_percent
    gaps = (
        integrity.edf_gap_percent >= max_gap_percent
        or integrity.edf_longest_gap_s > max_longest_gap_s
    )
    return "review" if duration_mismatch or trimmed or gaps else "pass"


def check_pair(
    edf_path: Path,
    fif_path: Path,
    *,
    duration_tolerance_s: float,
    min_gap_s: float,
    chunk_duration_s: float,
    max_gap_percent: float = 10.0,
    max_longest_gap_s: float = 21600.0,
    max_trimmed_percent: float = 10.0,
) -> tuple[IntegrityResult, list[Gap]]:
    mne = import_mne()
    summary = load_source_summary(fif_path, edf_path)
    gap_samples = summary.signal_gap_samples_for(min_gap_s) if summary is not None else None
    if summary is not None and gap_samples is not None:
        # Everything this check needs from the EDF was recorded while it was
        # downsampled; opening it would read the whole file again.
        print(f"EDF integrity from the downsample source summary: {summary.path}")
        edf_duration_s = summary.n_times / summary.sfreq
        meas_date = summary.meas_date
        annotations = list(summary.annotations)
        # The summary's gaps and annotations already cover only the part of the
        # EDF the FIF kept.
        edf_gaps = build_gaps(
            "edf", edf_path, gaps_at_least(gap_samples, summary.sfreq, min_gap_s),
            annotations=annotations, meas_date=meas_date,
        )
        fif = mne.io.read_raw_fif(fif_path, preload=False, verbose="ERROR")
        try:
            fif_duration_s = fif.n_times / float(fif.info["sfreq"])
            trimmed_s = trimmed_seconds(fif.annotations)
        finally:
            fif.close()
    else:
        edf = mne.io.read_raw_edf(
            edf_path, preload=False, infer_types=True, verbose="ERROR"
        )
        set_configured_channel_types(edf, default_channel_labels())
        fif = mne.io.read_raw_fif(fif_path, preload=False, verbose="ERROR")
        try:
            edf_duration_s = edf.n_times / float(edf.info["sfreq"])
            fif_duration_s = fif.n_times / float(fif.info["sfreq"])
            trimmed_s = trimmed_seconds(fif.annotations)
            meas_date = edf.info.get("meas_date")
            drop_trimmed_tail(edf, trimmed_s)  # reported below as one gap, not scanned
            annotations = _annotation_tuples(edf)
            edf_gaps = collect_gaps(
                edf,
                "edf",
                edf_path,
                min_gap_s=min_gap_s,
                chunk_duration_s=chunk_duration_s,
            )
        finally:
            edf.close()
            fif.close()
    if trimmed_s:
        edf_gaps.append(trailing_zeros_gap(edf_path, edf_duration_s, trimmed_s, meas_date))
    parts_trimmed_s = sum(seconds for _onset, seconds, _part in concat_part_trims(annotations))

    duration_difference_s = fif_duration_s - (edf_duration_s - trimmed_s)
    merged_gaps = _merge_intervals((gap.start_s, gap.end_s) for gap in edf_gaps)
    gap_durations = [end_s - start_s for start_s, end_s in merged_gaps]
    gap_total_s = sum(gap_durations)
    gap_percent = 100.0 * gap_total_s / edf_duration_s if edf_duration_s else 0.0
    longest_gap_s = max(gap_durations, default=0.0)
    result = IntegrityResult(
        recording=edf_path.stem,
        edf_path=str(edf_path),
        fif_path=str(fif_path),
        edf_duration_s=edf_duration_s,
        fif_duration_s=fif_duration_s,
        edf_trailing_zeros_trimmed_s=trimmed_s,
        concat_parts_trailing_zeros_trimmed_s=parts_trimmed_s,
        edf_fif_difference_s=duration_difference_s,
        edf_gap_count=len(edf_gaps),
        edf_gap_total_s=gap_total_s,
        edf_gap_percent=gap_percent,
        edf_longest_gap_s=longest_gap_s,
        status="",
    )
    status = integrity_status(
        result,
        duration_tolerance_s=duration_tolerance_s,
        max_gap_percent=max_gap_percent,
        max_longest_gap_s=max_longest_gap_s,
        max_trimmed_percent=max_trimmed_percent,
    )
    return replace(result, status=status), edf_gaps


def check_pair_against(
    edf_path: Path,
    fif_path: Path,
    thresholds: QCThresholds | None = None,
) -> tuple[IntegrityResult, list[Gap]]:
    """`check_pair` with the integrity thresholds taken from `QCThresholds`.

    `thresholds` defaults to the repository's quality-control configuration.
    """
    thresholds = thresholds or default_qc_thresholds()
    return check_pair(
        edf_path,
        fif_path,
        duration_tolerance_s=thresholds.duration_tolerance_s,
        min_gap_s=thresholds.min_gap_s,
        chunk_duration_s=thresholds.gap_scan_chunk_seconds,
        max_gap_percent=thresholds.max_gap_percent,
        max_longest_gap_s=thresholds.max_longest_gap_s,
        max_trimmed_percent=thresholds.max_trimmed_percent,
    )


def check_session(
    subject: str | int,
    *,
    date: str | int | None = None,
    session: str | int | None = None,
    rawdata_root: str | Path | None = None,
    derivatives_root: str | Path | None = None,
    thresholds: QCThresholds | None = None,
) -> list[tuple[IntegrityResult, list[Gap]]]:
    """Check every EDF/FIF pair in one subject's session.

    The roots default to the active data-location profile. Override single
    thresholds with `with_overrides(default_qc_thresholds(), min_gap_s=2.0)`.
    """
    rawdata_root, derivatives_root = resolve_data_roots(rawdata_root, derivatives_root)
    return [
        check_pair_against(edf_path, fif_path, thresholds)
        for edf_path, fif_path in select_recordings(
            rawdata_root, derivatives_root, subject=subject, date=date, session=session
        )
    ]


def save_integrity_summary(results: Sequence[IntegrityResult], path: str | Path) -> Path:
    """Write one CSV row per checked pair."""
    return save_csv_rows(
        [asdict(result) for result in results],
        list(IntegrityResult.__dataclass_fields__),
        path,
    )


def save_integrity_gaps(gaps: Sequence[Gap], path: str | Path) -> Path:
    """Write one CSV row per detected gap."""
    return save_csv_rows(
        [asdict(gap) for gap in gaps], list(Gap.__dataclass_fields__), path
    )


def _format_gap(index: int, gap: Gap) -> str:
    """Format only one gap's duration for concise terminal output."""
    return f"    Gap {index}: {gap.duration_s:.3f} seconds"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--edf", default=None, help="Check one explicit raw EDF.")
    parser.add_argument("--fif", default=None, help="Matching derivative FIF.")
    parser.add_argument(
        "--subject", "--subjid", dest="subject", default=None,
        help="Subject ID, for example 66 or sub-066.",
    )
    session_selector = parser.add_mutually_exclusive_group()
    session_selector.add_argument("--date", default=None, help="Session date: YYYYMMDD.")
    session_selector.add_argument(
        "--session", default=None, help="Session number, for example 1 or ses-1."
    )
    parser.add_argument("--rawdata-root", default=None)
    parser.add_argument("--derivatives-root", default=None)
    parser.add_argument("--edf-pattern", default="**/*.edf")
    parser.add_argument("--fif-pattern", default="**/*_raw.fif")
    parser.add_argument(
        "--qc-config",
        default=str(DEFAULT_QUALITY_CONTROL_CONFIG_PATH),
        help=f"Quality-control threshold YAML (default: {DEFAULT_QUALITY_CONTROL_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--duration-tolerance", type=float, default=None, metavar="SECONDS"
    )
    parser.add_argument("--min-gap", type=float, default=None, metavar="SECONDS")
    parser.add_argument(
        "--chunk-duration",
        type=float,
        default=None,
        metavar="SECONDS",
        help="EDF scan chunk size (default: from --qc-config).",
    )
    parser.add_argument(
        "--max-gap-percent",
        type=float,
        default=None,
        metavar="PERCENT",
        help="Flag for review when combined gap time reaches this percent of the "
        "recording (default: from --qc-config).",
    )
    parser.add_argument(
        "--max-longest-gap",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Flag for review when the single longest gap exceeds this many "
        "seconds (default: from --qc-config).",
    )
    parser.add_argument(
        "--max-trimmed-percent",
        type=float,
        default=None,
        metavar="PERCENT",
        help="Flag for review when trimmed all-zero tails reach this percent of "
        "the session (default: from --qc-config).",
    )
    parser.add_argument(
        "--summary",
        nargs="?",
        const="recording_integrity.csv",
        default=None,
        help="Optionally save the summary in the shared session QC directory.",
    )
    parser.add_argument(
        "--gaps",
        nargs="?",
        const="recording_gaps.csv",
        default=None,
        help="Optionally save gaps in the shared session QC directory.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        thresholds = with_overrides(
            load_qc_thresholds(args.qc_config),
            duration_tolerance_s=args.duration_tolerance,
            min_gap_s=args.min_gap,
            gap_scan_chunk_seconds=args.chunk_duration,
            max_gap_percent=args.max_gap_percent,
            max_longest_gap_s=args.max_longest_gap,
            max_trimmed_percent=args.max_trimmed_percent,
        )
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if bool(args.edf) != bool(args.fif):
        parser.error("--edf and --fif must be supplied together")
    has_session_selector = args.date is not None or args.session is not None
    if args.subject is None and has_session_selector:
        parser.error("--date or --session requires --subject")
    if args.subject is not None and not has_session_selector:
        parser.error("--subject requires either --date or --session")
    if args.edf and (args.subject is not None or has_session_selector):
        parser.error("use either explicit --edf/--fif paths or subject/session selectors")

    if args.edf:
        edf_path = Path(args.edf).resolve(strict=False)
        fif_path = Path(args.fif).resolve(strict=False)
        rawdata_root = Path(args.rawdata_root or edf_path.parent).resolve(strict=False)
        derivatives_root = Path(
            args.derivatives_root or fif_path.parent
        ).resolve(strict=False)
        pairs = [(edf_path, fif_path)]
    else:
        rawdata_root = Path(args.rawdata_root or get_rawdata_root()).resolve(strict=False)
        derivatives_root = Path(
            args.derivatives_root or get_derivatives_root()
        ).resolve(strict=False)
        if args.subject is not None:
            pairs = select_recordings(
                rawdata_root,
                derivatives_root,
                subject=args.subject,
                date=args.date,
                session=args.session,
            )
        else:
            pairs = pair_recordings(
                rawdata_root,
                derivatives_root,
                edf_pattern=args.edf_pattern,
                fif_pattern=args.fif_pattern,
            )
    if not pairs:
        parser.error("No matching EDF/FIF pairs found")

    results: list[IntegrityResult] = []
    gaps: list[Gap] = []
    for edf_path, fif_path in pairs:
        print(f"Checking {edf_path} <-> {fif_path}")
        result, pair_gaps = check_pair_against(edf_path, fif_path, thresholds)
        results.append(result)
        gaps.extend(pair_gaps)
        trimmed = (
            f"trailing zeros trimmed={result.edf_trailing_zeros_trimmed_s:.3f}s, "
            if result.edf_trailing_zeros_trimmed_s
            else ""
        ) + (
            f"zeros trimmed from concatenated parts="
            f"{result.concat_parts_trailing_zeros_trimmed_s:.3f}s, "
            if result.concat_parts_trailing_zeros_trimmed_s
            else ""
        )
        print(
            f"  {result.status}: EDF={result.edf_duration_s:.3f}s, "
            f"FIF={result.fif_duration_s:.3f}s, {trimmed}"
            f"difference={result.edf_fif_difference_s:+.3f}s, "
            f"gaps={len(pair_gaps)} ({result.edf_gap_total_s:.3f}s, "
            f"{result.edf_gap_percent:.3f}% of recording, "
            f"longest={result.edf_longest_gap_s:.3f}s)"
        )
        if pair_gaps:
            print("  Detected gaps:")
            for index, gap in enumerate(pair_gaps, start=1):
                print(_format_gap(index, gap))
        else:
            print("  Detected gaps: none")

    def output_path(requested: str) -> Path:
        path = Path(requested)
        if path.is_absolute():
            return path
        if len(pairs) != 1:
            parser.error("relative QC outputs require a single selected recording")
        return quality_control_output_path(
            recording_output_name(path, pairs[0][0]),
            pairs[0][0], rawdata_root, derivatives_root,
        )

    if args.summary:
        save_integrity_summary(results, output_path(args.summary))
    if args.gaps:
        save_integrity_gaps(gaps, output_path(args.gaps))
    return 1 if any(result.status != "pass" for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
