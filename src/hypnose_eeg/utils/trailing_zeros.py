"""Find, cut off and mark the all-zero run at the end of a recording.

Some exported EDFs run on long after their signal stops, every channel 0: the
April 2026 exports all end at 2026-05-05 17:23, however little their
acquisition recorded (sub-055 ses-009 recording-002 has signal for its first
22 of 193 h). The file stores a digital 0, which its scaling can read back as
a tiny constant rather than 0 exactly -- 4.5e-10 V in those exports, whose
8-character physical range is not quite symmetric -- so a zero here is a value
a channel holds unchanged, within `ZERO_TOLERANCE_V` of 0.

Concatenation cuts each part's tail off before joining the parts
(`concatenate_recordings.py`). The parts' timestamps then place them correctly:
a tail running past the next part's start had pushed that part days late. Each
trimmed part is marked in the concatenated EDF with a zero-duration
`CONCAT_PART_TRAILING_ZEROS_TRIMMED <seconds>s <part file>` annotation in the
part's last kept second.

Downsampling cuts the tail off whatever EDF it reads, before loading it
(`downsample_recordings.py`). It marks the FIF it writes with a zero-duration
`TRAILING_ZEROS_TRIMMED <seconds>s` annotation in the FIF's last second. The
integrity QC reads both kinds of mark to tell a trimmed recording from a
truncated one and to report the tails. Steps that read the EDF again skip the
tail the FIF was trimmed of.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

import numpy as np

from hypnose_eeg.io.mne_io import import_mne

TRIMMED_MARKER = "TRAILING_ZEROS_TRIMMED"
_MARKER = re.compile(rf"^{TRIMMED_MARKER} (\d+(?:\.\d*)?)s$")
# Distinct from TRIMMED_MARKER, which it must not match: downsampling copies the
# concatenated EDF's annotations into the FIF.
CONCAT_PART_MARKER = "CONCAT_PART_TRAILING_ZEROS_TRIMMED"
_CONCAT_PART = re.compile(rf"^{CONCAT_PART_MARKER} (\d+(?:\.\d*)?)s (.+)$")
# Covers a stored 0 read back through any 16-bit scaling up to +-3.2 mV (half a
# step is then 0.05 uV); EEG is tens of uV and never holds still on every channel.
ZERO_TOLERANCE_V = 1e-7
# The shortest tail concatenation and downsampling cut off by default.
DEFAULT_TRAILING_ZEROS_MIN_S = 1.0


def trailing_zero_start(raw: Any, *, max_chunk_bytes: int = 256 * 2**20) -> int:
    """The first sample of the zero run that ends `raw`.

    In that run every channel holds, unchanged, the value it ends on, and that
    value is within `ZERO_TOLERANCE_V` of 0. `raw.n_times` when there is no
    such run; 0 when it is the whole recording. Non-finite values end the run.
    Reads backwards in chunks of up to `max_chunk_bytes` (float64), so an
    unloaded `raw` has only its zero tail and the chunk before it read. Large
    chunks matter: each read of an unloaded EDF costs ~0.7 s however short.
    """
    n_times = int(raw.n_times)
    if n_times == 0:
        return 0
    final = raw.get_data(start=n_times - 1, stop=n_times)
    if not np.all(np.abs(final) <= ZERO_TOLERANCE_V):
        return n_times
    chunk = max(1, max_chunk_bytes // (8 * len(final)))
    stop = n_times
    while stop > 0:
        start = max(0, stop - chunk)
        changed = np.flatnonzero((raw.get_data(start=start, stop=stop) != final).any(axis=0))
        if changed.size:
            return start + int(changed[-1]) + 1
        stop = start
    return 0


def trim_trailing_zeros(raw: Any, min_seconds: float | None, name: str) -> int:
    """Crop the unloaded `raw` before its zero tail when that lasts at least
    `min_seconds`, reporting it; the number of samples kept.

    Keeps everything when `min_seconds` is None or the tail is shorter. Raises
    ValueError when `raw` (named `name` in messages) is zero throughout.
    """
    n_times = int(raw.n_times)
    if min_seconds is None:
        return n_times
    sfreq = float(raw.info["sfreq"])
    kept = trailing_zero_start(raw)
    if kept == 0:
        raise ValueError(f"{name} is zero on every channel throughout")
    trimmed_s = (n_times - kept) / sfreq
    if trimmed_s < min_seconds:
        return n_times
    print(
        f"Trailing zeros: every channel of {name} holds 0 for its last "
        f"{trimmed_s / 3600:.2f} h (from {kept / sfreq / 3600:.2f} h to "
        f"{n_times / sfreq / 3600:.2f} h); using only the first {kept / sfreq / 3600:.2f} h."
    )
    crop_to_samples(raw, kept)
    return kept


def concat_part_description(trimmed_s: float, part_name: str) -> str:
    """The annotation marking a concatenated part trimmed of `trimmed_s` of zeros."""
    return f"{CONCAT_PART_MARKER} {trimmed_s:.3f}s {part_name}"


def concat_part_trims(
    annotations: Iterable[tuple[float, float, str]],
) -> list[tuple[float, float, str]]:
    """`(onset, trimmed seconds, part file)` for each concatenation part-trim mark
    among `(onset, duration, description)` annotations."""
    trims = []
    for onset, _duration, description in annotations:
        match = _CONCAT_PART.match(str(description))
        if match:
            trims.append((float(onset), float(match.group(1)), match.group(2)))
    return trims


def crop_to_samples(raw: Any, n_samples: int) -> None:
    """Crop `raw` to its first `n_samples` samples (in place; it need not be loaded)."""
    if n_samples >= raw.n_times:
        return
    if n_samples < 1:
        raise ValueError("cannot crop a recording to no samples")
    raw.crop(tmin=0.0, tmax=(n_samples - 1) / float(raw.info["sfreq"]))
    if raw.n_times != n_samples:  # crop works in seconds; this must stay exact
        raise RuntimeError(f"cropping to {n_samples} samples kept {raw.n_times}")


def mark_trimmed(raw: Any, trimmed_s: float) -> None:
    """Annotate `raw` as having had `trimmed_s` seconds of trailing zeros cut off.

    The zero-duration annotation goes 1 s before the end: FIF stores onsets as
    float32, so one at the last sample could read back past the data and be
    dropped. Its name starts with neither BAD nor EDGE, so MNE never rejects
    data by it.
    """
    mne = import_mne()
    onset = max(0.0, float(raw.times[-1]) - 1.0)
    if raw.annotations.orig_time is not None:
        onset += raw.first_time  # onsets then count from the measurement start
    raw.set_annotations(
        raw.annotations
        + mne.Annotations(
            [onset], [0.0], [f"{TRIMMED_MARKER} {trimmed_s:.6f}s"],
            orig_time=raw.annotations.orig_time,
        )
    )


def trimmed_seconds(annotations: Iterable[Mapping[str, Any]]) -> float:
    """The trailing zeros a FIF's annotations say were trimmed from its EDF; 0.0 if none."""
    for annotation in annotations:
        match = _MARKER.match(str(annotation["description"]))
        if match:
            return float(match.group(1))
    return 0.0


def drop_trimmed_tail(edf: Any, trimmed_s: float) -> None:
    """Crop the full EDF `edf` to the part a FIF marked with `trimmed_s` kept."""
    if trimmed_s:
        crop_to_samples(edf, edf.n_times - int(round(trimmed_s * float(edf.info["sfreq"]))))
