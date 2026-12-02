from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch

from hypnose_eeg.pipeline.steps import StepFailed
from hypnose_eeg.preprocessing.downsample_recordings import EdfDownsampler
from hypnose_eeg.utils.memory_limit import (
    GIB,
    data_limit_for,
    is_out_of_memory,
    slurm_memory_bytes,
)


class SlurmMemoryTests(unittest.TestCase):
    def test_reads_mem_per_node_in_megabytes(self) -> None:
        self.assertEqual(slurm_memory_bytes({"SLURM_MEM_PER_NODE": "32768"}), 32 * GIB)

    def test_mem_per_cpu_counts_once_per_cpu_of_the_task(self) -> None:
        env = {"SLURM_MEM_PER_CPU": "8192", "SLURM_CPUS_PER_TASK": "4"}
        self.assertEqual(slurm_memory_bytes(env), 32 * GIB)

    def test_outside_slurm_there_is_no_limit(self) -> None:
        self.assertIsNone(slurm_memory_bytes({}))
        self.assertIsNone(slurm_memory_bytes({"SLURM_MEM_PER_NODE": "lots"}))

    def test_the_cap_leaves_a_tenth_or_at_least_a_gibibyte_of_headroom(self) -> None:
        self.assertEqual(data_limit_for(64 * GIB), 64 * GIB - int(64 * GIB * 0.1))
        self.assertEqual(data_limit_for(4 * GIB), 3 * GIB)


class OutOfMemoryDetectionTests(unittest.TestCase):
    def test_a_memory_error_wrapped_by_a_failed_step_counts(self) -> None:
        wrapped = StepFailed("preprocessing:downsample", "m", 1, error=MemoryError())
        self.assertTrue(is_out_of_memory(wrapped))
        self.assertTrue(is_out_of_memory(MemoryError()))

    def test_other_failures_do_not(self) -> None:
        self.assertFalse(is_out_of_memory(StepFailed("qc:summary", "m", 1)))
        self.assertFalse(is_out_of_memory(StepFailed("x", "m", 1, error=ValueError())))
        self.assertFalse(is_out_of_memory(FileNotFoundError()))

    def test_a_step_loop_lets_a_memory_error_through(self) -> None:
        downsampler = EdfDownsampler("/nonexistent", "/nonexistent", 128.0)
        with patch.object(downsampler, "find_edf_files", return_value=["a.edf"]), \
                patch.object(downsampler, "downsample_file", side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                downsampler.downsample_all()


@unittest.skipUnless(sys.platform.startswith("linux"), "RLIMIT_DATA covers mmap on Linux")
class CapTests(unittest.TestCase):
    def test_an_allocation_past_the_cap_raises_memory_error_and_the_process_carries_on(self) -> None:
        # A 3 GiB "job": capped at 2 GiB, so a 2.5 GiB array fails and a small one still works.
        script = textwrap.dedent(
            """
            import numpy as np
            from hypnose_eeg.utils.memory_limit import apply_slurm_memory_limit
            apply_slurm_memory_limit({"SLURM_MEM_PER_NODE": "3072"})
            try:
                np.ones(int(2.5 * 1024**3) // 8)
            except MemoryError:
                print("memory-error")
            print(np.ones(1000).sum())
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Python capped at 2.0 GiB", result.stdout)
        self.assertIn("memory-error", result.stdout)
        self.assertIn("1000.0", result.stdout)


if __name__ == "__main__":
    unittest.main()
