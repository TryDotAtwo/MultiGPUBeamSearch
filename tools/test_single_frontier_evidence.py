"""Producer-shaped regression checks for the acceptance consumer, run on Actions."""
from pathlib import Path
import tempfile
import unittest

from single_frontier_evidence import (
    classify_failure, compare_snapshots, read_worker_depths, replay, require_matched_pair, summarize_performance,
)
from prepare_single_frontier_request import validate


def result(mode):
    return {"mode": mode, "binary_sha256": "binary", "graph_hash": "graph", "model_hash": "model",
            "beam_width": 64, "devices": [0, 1], "max_steps": 6, "start_state": [1, 0],
            "target_state": [0, 1], "execution_parameters": {"B_GLOBAL": 64}, "status": "budget",
            "path_found": False, "path": None, "elapsed_seconds": 6,
            "ranks": {str(rank): {"depths": {str(depth): {
                "parents": (1 - rank) if depth == 0 else 32,
                "seconds": 0.8 + 0.1 * rank - 0.2 * mode} for depth in range(6)}} for rank in (0, 1)},
            "vram": {"peak_used_bytes": [1000 - 100 * mode] * 2,
                     "interval_seconds": 0.02, "samples": 10}}


class EvidenceTests(unittest.TestCase):
    def test_same_binary_full_layer_comparison(self):
        comparison = summarize_performance(result(0), result(1))
        self.assertEqual(comparison["matched_depths"], [3, 4, 5])
        self.assertAlmostEqual(comparison["full_layer_speedup"], 0.9 / 0.7)
        self.assertEqual(comparison["observed_peak_vram_saved_bytes"], 200)

    def test_changed_work_or_missing_physical_rank_cannot_pass(self):
        for field in ("binary_sha256", "beam_width", "start_state"):
            candidate = result(1)
            candidate[field] = "different"
            with self.assertRaises(ValueError):
                require_matched_pair(result(0), candidate)
        candidate = result(1)
        candidate["ranks"]["1"]["depths"].pop("5")
        with self.assertRaises(ValueError):
            summarize_performance(result(0), candidate)
        candidate = result(1)
        candidate["ranks"]["1"]["depths"]["4"]["parents"] = 31
        with self.assertRaises(ValueError):
            summarize_performance(result(0), candidate)

    def test_effective_mode_and_completed_layer_trace(self):
        text = "single_frontier=1\nruntime_depth_start=0 frontier_size=1\nruntime_depth_done=0 depth_sec=0.2\n"
        self.assertEqual(read_worker_depths(text, 1)[0]["parents"], 1)
        with self.assertRaises(ValueError):
            read_worker_depths(text, 0)
        with self.assertRaises(ValueError):
            read_worker_depths(text + "runtime_depth_done=0 depth_sec=0.3\n", 1)

    def test_exact_rank_order_and_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline, candidate = Path(directory) / "a", Path(directory) / "b"
            baseline.mkdir()
            candidate.mkdir()
            for root in (baseline, candidate):
                (root / "depth_0_rank_0.bin").write_bytes(b"\x01\x00\x00\x00")
                (root / "depth_0_rank_1.bin").write_bytes(b"\x00\x01\x00\x00")
            kwargs = dict(ranks=2, state_len=2, storage_len=4, depths=[0])
            self.assertEqual(compare_snapshots(baseline, candidate, **kwargs)[0]["states"], 2)
            for invalid in (b"\x00\x01\x00\x00", b"\x01\x00\x00\x01", b"\x01"):
                (candidate / "depth_0_rank_0.bin").write_bytes(invalid)
                with self.assertRaises(ValueError):
                    compare_snapshots(baseline, candidate, **kwargs)
            (candidate / "depth_0_rank_0.bin").unlink()
            with self.assertRaises(ValueError):
                compare_snapshots(baseline, candidate, **kwargs)

    def test_independent_permutation_replay(self):
        self.assertTrue(replay([1, 0], [0, 1], [[1, 0]], [0]))
        self.assertFalse(replay([1, 0], [0, 1], [[1, 0]], [0, 0]))
        self.assertFalse(replay([1, 0], [0, 1], [[1, 0]], [-1]))

    def test_failed_trials_keep_the_actual_failure_class(self):
        self.assertEqual(classify_failure("CUDA error: out of memory"), "oom")
        self.assertEqual(classify_failure("native process timed out after 900s"), "timeout")
        self.assertEqual(classify_failure("CUDA error: illegal memory access"), "failed")

    def test_equal_length_different_paths_fail_exact_parity(self):
        baseline, candidate = result(0), result(1)
        baseline.update(path_found=True, status="found", path=[0, 1])
        candidate.update(path_found=True, status="found", path=[1, 0])
        with self.assertRaisesRegex(ValueError, "exact move sequences"):
            require_matched_pair(baseline, candidate)
        candidate["path"] = [0, 1]
        require_matched_pair(baseline, candidate)

    def test_marker_budget_and_large_width_inputs(self):
        values = {"budget_usd": 10, "max_hourly_usd": 3, "lease_minutes": 180}
        request = validate(values, "a" * 40)
        self.assertEqual(request["large_beams"], "8388608,4194304")
        self.assertEqual(request["search_timeout_seconds"], 2700)
        for replacement in ({"budget_usd": 11}, {"budget_usd": "nan"}, {"lease_minutes": 241},
                            {"large_beams": "4194304,8388608"}, {"max_hourly_usd": 0}):
            with self.assertRaises(ValueError):
                validate(dict(values, **replacement), "a" * 40)


if __name__ == "__main__":
    unittest.main()
