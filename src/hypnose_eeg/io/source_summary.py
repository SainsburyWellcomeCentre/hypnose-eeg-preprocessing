"""What later steps need from a recording's full-rate EDF, recorded while it is downsampled.

Downsampling is the one step that has to read a session's whole full-rate EDF.
The clipping check in `prescan_artifacts.py` and `detect_artifacts.py` and the
recording-integrity check in QC each used to read the whole EDF again, from
/ceph, for a few numbers: an edge (clipping) fraction per EEG channel and epoch,
the EDF's duration and annotations, and its constant/non-finite runs. Merely
opening an EDF+ with MNE reads every data record too, to collect its
annotations, so even the integrity check's "header" look was a full pass.

`downsample_recordings.py` therefore computes those numbers while it has the
signal in memory -- with the same functions the later steps run, so the values
are identical -- and writes them beside the FIF as
`<edf stem>_source-summary.npz`. The later steps use the summary when it
matches, and read the EDF as before when it does not:

- it must describe the same EDF: same file name, size and modification time
  (not a content hash, which would mean reading the whole file again);
- the channel labels that decide which channels are EEG/EMG must be unchanged;
- the clipping check's epoch length must match, and every EEG channel it asks
  for must be in the summary;
- the integrity check's minimum gap must be no shorter than the one the summary
  was made with, since shorter runs were not kept.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from hypnose_eeg.io.mne_io import default_channel_labels

SUMMARY_SUFFIX = "_source-summary.npz"
FORMAT_VERSION = 1


def source_summary_path(fif_path: str | Path, edf_path: str | Path) -> Path:
    """Where the summary of `edf_path` sits: beside the FIF made from it."""
    return Path(fif_path).parent / f"{Path(edf_path).stem}{SUMMARY_SUFFIX}"


def edf_identity(edf_path: str | Path) -> tuple[str, int, int]:
    """`(name, size, modification time in ns)`: what a summary must match."""
    path = Path(edf_path)
    stat = path.stat()
    return path.name, int(stat.st_size), int(stat.st_mtime_ns)


@dataclass(frozen=True)
class SourceSummary:
    """One EDF's clipping fractions, duration, annotations and signal gaps."""

    path: Path
    edf_name: str
    edf_size_bytes: int
    edf_mtime_ns: int
    channel_labels: tuple[str, ...]
    sfreq: float
    n_times: int
    meas_date: datetime | None
    annotations: tuple[tuple[float, float, str], ...]
    edge_epoch_seconds: float
    edge_channels: tuple[str, ...]
    edge_fraction: np.ndarray  # complete source epochs x edge_channels
    gap_min_s: float
    gap_samples: tuple[tuple[int, int], ...]  # merged [start, end) runs >= gap_min_s

    def edge_fractions_for(
        self, channels: Sequence[str], epoch_seconds: float
    ) -> np.ndarray | None:
        """Edge fractions of `channels`, in that order, or None if not recorded."""
        if float(epoch_seconds) != self.edge_epoch_seconds:
            return None
        if any(channel not in self.edge_channels for channel in channels):
            return None
        columns = [self.edge_channels.index(channel) for channel in channels]
        return self.edge_fraction[:, columns]

    def signal_gap_samples_for(self, min_gap_s: float) -> list[tuple[int, int]] | None:
        """Signal runs for a check that keeps runs of `min_gap_s` or longer, or
        None when the summary dropped runs that short."""
        if float(min_gap_s) < self.gap_min_s:
            return None
        return list(self.gap_samples)

    def write(self) -> Path:
        """Save atomically, so a step killed mid-write leaves no partial summary."""
        meta = {
            "format_version": FORMAT_VERSION,
            "edf_name": self.edf_name,
            "edf_size_bytes": self.edf_size_bytes,
            "edf_mtime_ns": self.edf_mtime_ns,
            "channel_labels": list(self.channel_labels),
            "sfreq": self.sfreq,
            "n_times": self.n_times,
            "meas_date": self.meas_date.isoformat() if self.meas_date is not None else None,
            "annotations": [list(annotation) for annotation in self.annotations],
            "edge_epoch_seconds": self.edge_epoch_seconds,
            "edge_channels": list(self.edge_channels),
            "gap_min_s": self.gap_min_s,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(self.path.name + ".partial")
        with partial.open("wb") as handle:
            np.savez(
                handle,
                meta=np.array(json.dumps(meta)),
                edge_fraction=np.asarray(self.edge_fraction, dtype=np.float64),
                gap_samples=np.asarray(self.gap_samples, dtype=np.int64).reshape(-1, 2),
            )
        os.replace(partial, self.path)
        return self.path


def make_source_summary(
    path: str | Path,
    identity: tuple[str, int, int],
    *,
    sfreq: float,
    n_times: int,
    meas_date: datetime | None,
    annotations: Iterable[tuple[float, float, str]],
    edge_epoch_seconds: float,
    edge_channels: Sequence[str],
    edge_fraction: np.ndarray,
    gap_min_s: float,
    gap_samples: Iterable[tuple[int, int]],
) -> SourceSummary:
    name, size, mtime_ns = identity
    return SourceSummary(
        path=Path(path),
        edf_name=name,
        edf_size_bytes=size,
        edf_mtime_ns=mtime_ns,
        channel_labels=tuple(default_channel_labels()),
        sfreq=float(sfreq),
        n_times=int(n_times),
        meas_date=meas_date,
        annotations=tuple(
            (float(onset), float(duration), str(description))
            for onset, duration, description in annotations
        ),
        edge_epoch_seconds=float(edge_epoch_seconds),
        edge_channels=tuple(str(channel) for channel in edge_channels),
        edge_fraction=np.asarray(edge_fraction, dtype=np.float64),
        gap_min_s=float(gap_min_s),
        gap_samples=tuple((int(start), int(end)) for start, end in gap_samples),
    )


def load_source_summary(
    fif_path: str | Path, edf_path: str | Path
) -> SourceSummary | None:
    """The summary of `edf_path` beside `fif_path`, or None when there is none
    or it no longer describes that EDF (the caller then reads the EDF)."""
    path = source_summary_path(fif_path, edf_path)
    if not path.is_file():
        return None
    try:
        identity = edf_identity(edf_path)
    except OSError:
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            meta = json.loads(str(stored["meta"]))
            edge_fraction = np.array(stored["edge_fraction"], dtype=np.float64)
            gap_samples = np.array(stored["gap_samples"], dtype=np.int64).reshape(-1, 2)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Ignoring unreadable source summary {path} ({exc}); reading the EDF.")
        return None

    if meta.get("format_version") != FORMAT_VERSION:
        print(f"Source summary {path} is from another version; reading the EDF.")
        return None
    stored_identity = (meta["edf_name"], meta["edf_size_bytes"], meta["edf_mtime_ns"])
    if tuple(stored_identity) != identity:
        print(f"Source summary {path} describes an older {identity[0]}; reading the EDF.")
        return None
    if tuple(meta["channel_labels"]) != tuple(default_channel_labels()):
        print(f"Source summary {path} used other channel labels; reading the EDF.")
        return None
    meas_date = meta["meas_date"]
    return SourceSummary(
        path=path,
        edf_name=meta["edf_name"],
        edf_size_bytes=int(meta["edf_size_bytes"]),
        edf_mtime_ns=int(meta["edf_mtime_ns"]),
        channel_labels=tuple(meta["channel_labels"]),
        sfreq=float(meta["sfreq"]),
        n_times=int(meta["n_times"]),
        meas_date=datetime.fromisoformat(meas_date) if meas_date else None,
        annotations=tuple(
            (float(onset), float(duration), str(description))
            for onset, duration, description in meta["annotations"]
        ),
        edge_epoch_seconds=float(meta["edge_epoch_seconds"]),
        edge_channels=tuple(meta["edge_channels"]),
        edge_fraction=edge_fraction,
        gap_min_s=float(meta["gap_min_s"]),
        gap_samples=tuple((int(start), int(end)) for start, end in gap_samples.tolist()),
    )
