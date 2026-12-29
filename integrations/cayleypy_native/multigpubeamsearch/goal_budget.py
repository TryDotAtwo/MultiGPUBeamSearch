"""One total path budget across forward expansion, suffix scan and reverse BFS."""
from __future__ import annotations

from dataclasses import dataclass
from .errors import NativeUnavailable, NativeBackendError


# Both native suffix columns hold 64 bits at five bits per move.
MOVE_BITS = 5
PACKED = 64 // MOVE_BITS
# Historical contract for explicit BFS requests only. Automatic BFS takes
# the caller limit if supplied, otherwise uses the measured host/device bounds.
EXPLICIT_DEFAULT_ENTRIES = 1_048_576
BACKENDS = ("base_generators", "composed_permutations")


def validate_request(options):
    for name in ("touch_bfs_radius", "stream2_suffix_radius"):
        value = getattr(options, name)
        if (type(value) is str and value == "auto"):
            continue
        if type(value) is not int or not 0 <= value <= PACKED:
            raise ValueError(f"{name} must be 'auto' or an integer in [0, {PACKED}]")
    if (type(options.stream2_suffix_backend) is not str or
            options.stream2_suffix_backend not in ("auto", *BACKENDS)):
        raise ValueError("unknown stream2_suffix_backend")
    limit = options.touch_bfs_max_entries
    if limit is not None and (type(limit) is not int or not 0 < limit < 2**64):
        raise ValueError("touch_bfs_max_entries must be a positive uint64")


def fixed(value):
    return 0 if value == "auto" else value


def entry_limit(options):
    return options.touch_bfs_max_entries or EXPLICIT_DEFAULT_ENTRIES


def check_packing(contract, k1, k2):
    if (k1 or k2) and contract.move_count > 1 << MOVE_BITS:
        raise NativeUnavailable("native touch-BFS suffix packing supports at most 32 generators")
    if k2:
        count = 1
        for _ in range(k2):
            count = count * contract.move_count + 1
            if count >= 1 << 32:
                raise NativeUnavailable("native Stream 2 suffix IDs exceed uint32")


@dataclass(frozen=True)
class GoalBudget:
    maximum: int
    forward: int
    k1: int
    k2: int
    backend: str
    automatic: bool

    def bind(self, env, options):
        env.update(BEAM_SOLVED_NEIGHBORHOOD_RADIUS=str(self.k1),
                   BEAM_STREAM2_SUFFIX_RADIUS=str(self.k2),
                   BEAM_STREAM2_SUFFIX_BACKEND=self.backend,
                   BEAM_SOLVED_NEIGHBORHOOD_MAX_ENTRIES=str(
                       (options.touch_bfs_max_entries or 0) if self.automatic else entry_limit(options)))
        # An auto plan is selected only on the real execution. A synthetic
        # fixture, plan-only process or resident handshake must not accidentally
        # run a second selector against another workload.
        env["BEAM_AUTO_GOAL"] = "0"

    def execution(self, env, options):
        env["BEAM_AUTO_GOAL"] = "1" if self.automatic else "0"
        if self.automatic:
            env["BEAM_CANONICAL_GOAL_SUFFIX"] = "1"
            if getattr(options, "stream2_suffix_backend", "auto") == "auto":
                env.pop("BEAM_STREAM2_SUFFIX_BACKEND", None)

    def metadata(self, options):
        return dict(requested_max_steps=self.maximum, native_forward_depth_limit=self.forward,
                    configured_touch_bfs_radius=options.touch_bfs_radius,
                    configured_stream2_suffix_radius=getattr(options, "stream2_suffix_radius", 0),
                    effective_touch_bfs_radius=self.k1, effective_stream2_suffix_radius=self.k2,
                    stream2_suffix_backend=self.backend, goal_automatic=self.automatic,
                    touch_bfs_max_entries=(options.touch_bfs_max_entries if self.automatic
                                           else entry_limit(options)))


def budget(options, contract, maximum):
    from .backend import native_depth_budget
    a = options.touch_bfs_radius
    b = getattr(options, "stream2_suffix_radius", "auto")
    automatic = (a == b == "auto" and options.autotune and options.solution_mode == "first"
                 and maximum > 1 and contract.move_count <= 1 << MOVE_BITS)
    # Backward compatibility: the explicit BFS radius receives the first
    # claim on available suffix moves and the scan receives the remainder.
    left, k1 = native_depth_budget(maximum, fixed(a))
    forward, k2 = native_depth_budget(left, fixed(b)) if fixed(b) else (left, 0)
    check_packing(contract, k1, k2)
    backend = getattr(options, "stream2_suffix_backend", "auto")
    return GoalBudget(maximum, forward, k1, k2, BACKENDS[0] if backend == "auto" else backend,
                      automatic)
