"""Explicit process-local configuration, independent of competition launchers."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .inference_domain import MAX_PROBE_BATCH


_OWNER_FLAGS = ("stream3_owner_tiled", "stream5_shared_slot")
_CUDA_FLAGS = (*_OWNER_FLAGS, "stream5_compact_wire", "single_frontier", "final_birth_placement")


def owner_environment(options, world_size: int) -> dict[str, str]:
    """Fixed search policy shared by memory planning, probes and rank launch."""
    single = getattr(options, "single_frontier", None)
    birth = getattr(options, "final_birth_placement", None)
    env = {} if single is None else {"BEAM_SINGLE_FRONTIER": str(int(single))}
    if world_size <= 1:
        return env
    # Preserve the historical explicit opt-in. Automatic memory relief must
    # keep ordinal placement, including when the planner later selects one arena.
    if birth is not None or single is True:
        env["BEAM_FINAL_BIRTH_PLACEMENT"] = "1" if birth is None else str(int(birth))
    env.update({"BEAM_" + name.upper(): "1" for name in _OWNER_FLAGS
                if getattr(options, name, False)})
    # Missing lets the planner share the slot under memory pressure.
    # An explicit False is a private allocation request, including on max.
    if getattr(options, "stream5_shared_slot", None) is False:
        env["BEAM_STREAM5_SHARED_SLOT"] = "0"
    compact = getattr(options, "stream5_compact_wire", None)
    if compact is not None:
        env["BEAM_STREAM5_COMPACT_WIRE"] = str(int(compact))
    return env


@dataclass(frozen=True)
class NativeOptions:
    source_dir: Path | None = None
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "cayleypy-native")
    cutlass_dir: Path | None = None
    runner_path: Path | None = None
    devices: tuple[int, ...] | None = None
    num_gpus: int | None = None
    inference_backend: str = "auto"
    timeout_seconds: float = 3600.0
    build_timeout_seconds: float = 1800.0
    touch_bfs_radius: int | str = "auto"
    touch_bfs_max_entries: int | None = None
    solution_mode: str = "first"
    collect_extra_depths: int = 1
    max_collected_solutions: int = 2000
    build_jobs: int = 2
    warn_on_fallback: bool = True
    autotune: bool = True
    calibration_seconds: float = 90.0
    # None requests an observation scale derived from the active cohort.
    calibration_max_batch: int | None = None
    calibration_pipeline_seconds: float = 600.0
    calibration_frontier_max_states: int | None = None
    report_calibration: bool = True
    calibration_full_frontier: bool = False
    calibration_discover_capacity: bool = False
    experimental_index_sort: bool = False
    stream3_owner_tiled: bool | None = None
    stream5_shared_slot: bool | None = None
    stream5_compact_wire: bool | None = None
    # Only explicit True with unspecified placement retains the historical
    # birth order. Set final_birth_placement=False for single-arena ordinal.
    single_frontier: bool | None = None
    final_birth_placement: bool | None = None
    # "width" resolves K only. "working" opts into the legacy paired experiment.
    maximum_objective: str = "width"
    # Opt into one externally scheduled global beam. A path visible to
    # every rank is needed for the native NCCL rendezvous and termination.
    cluster_shared_dir: Path | None = None
    cluster_run_id: str | None = None

    # Numeric radii freeze a split. Omitting both delegates the complete
    # (K, K1, K2, representation) decision to the running search.
    stream2_suffix_radius: int | str = "auto"
    stream2_suffix_backend: str = "auto"

    def __post_init__(self):
        from .goal_budget import validate_request
        validate_request(self)
        if self.cluster_run_id is not None and self.cluster_shared_dir is None:
            raise ValueError("cluster_run_id requires cluster_shared_dir")
        for name in ("source_dir", "cache_dir", "cutlass_dir", "runner_path", "cluster_shared_dir"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value).expanduser().resolve())
        if self.devices is not None:
            object.__setattr__(self, "devices", tuple(self.devices))
        for name in _CUDA_FLAGS:
            if getattr(self, name) is not None and type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean or None")

        if type(self.maximum_objective) is not str or self.maximum_objective not in ("working", "width"):
            raise ValueError("maximum_objective must be working or width")
        from .rust_control import validate_options

        if validate_options(self):
            return
        self._validate_python()

    def _validate_python(self):
        if self.solution_mode not in ("first", "collect"):
            raise ValueError("solution_mode must be first or collect")
        if type(self.collect_extra_depths) is not int or not 0 <= self.collect_extra_depths < 2**32:
            raise ValueError("collect_extra_depths must be a nonnegative uint32")
        if type(self.max_collected_solutions) is not int or not 1 <= self.max_collected_solutions <= 1_000_000:
            raise ValueError("max_collected_solutions must be in [1, 1000000]")
        if self.inference_backend not in ("auto", "libtorch", "cutlass"):
            raise ValueError("inference_backend must be auto, libtorch, or cutlass")
        if self.num_gpus is not None and (type(self.num_gpus) is not int or self.num_gpus < 1):
            raise ValueError("num_gpus must be a positive integer")
        if self.num_gpus is not None and self.devices is not None:
            raise ValueError("specify num_gpus or devices, not both")
        if self.devices is not None:
            values = self.devices
            if not values or any(type(v) is not int or v < 0 for v in values) or len(set(values)) != len(values):
                raise ValueError("devices must be a nonempty sequence of distinct nonnegative CUDA indices")
        import math
        for name in ("timeout_seconds", "build_timeout_seconds", "calibration_seconds", "calibration_pipeline_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(self.autotune) is not bool:
            raise ValueError("autotune must be boolean")
        if type(self.experimental_index_sort) is not bool:
            raise ValueError("experimental_index_sort must be boolean")
        if type(self.report_calibration) is not bool:
            raise ValueError('report_calibration must be boolean')
        if type(self.calibration_discover_capacity) is not bool:
            raise ValueError('calibration_discover_capacity must be boolean')
        if self.calibration_discover_capacity and not self.autotune:
            raise ValueError('capacity discovery requires autotune')
        if type(self.calibration_full_frontier) is not bool:
            raise ValueError('calibration_full_frontier must be boolean')
        if self.calibration_max_batch is not None and (
                type(self.calibration_max_batch) is not int or
                not 1 <= self.calibration_max_batch <= MAX_PROBE_BATCH):
            raise ValueError(f"calibration_max_batch must be None or in [1, {MAX_PROBE_BATCH}]")
        if self.calibration_frontier_max_states is not None and (type(self.calibration_frontier_max_states) is not int or self.calibration_frontier_max_states<=0):
            raise ValueError('calibration_frontier_max_states must be positive')
        # The goal contract is validated before any Rust or Python dispatch.
        if type(self.build_jobs) is not int or self.build_jobs <= 0:
            raise ValueError("build_jobs must be a positive integer")


@dataclass(frozen=True)
class NativeOutcome:
    path: tuple[int, ...] | None
    elapsed_seconds: float
    effective_beam_width: int | None
    run_dir: Path | None
    metadata: dict[str, Any] = field(default_factory=dict)
