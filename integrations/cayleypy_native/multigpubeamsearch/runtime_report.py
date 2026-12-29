"""Observed saturated depths versus a normalized inference-curve reference."""
import math
import re


def state_identity(run_dir, world):
    """Require one proof per global rank in this request's log only."""
    unproven = "hash128_unproven"
    if run_dir is None or world <= 0:
        return unproven
    missing = {str(rank) for rank in range(world)}
    section = None  # A direct runner has no section header.
    try:
        with (run_dir / "native.log").open(encoding="utf-8", errors="replace") as log:
            for raw in log:
                line = raw.rstrip("\r\n")
                if line.startswith("[rank ") or line == "[launcher]":
                    section = line
                if "state_identity" not in line or line.startswith((
                        "state_identity_rank=", "state_identity_images=", "state_identity_seconds=")):
                    continue
                proof = re.fullmatch(r"state_identity rank=([0-9]+) status=affine_injective", line)
                if not proof or proof[1] not in missing:
                    return unproven
                rank = proof[1]
                if section not in (None, f"[rank {rank}]", f"[rank {rank} stdout.log]"):
                    return unproven
                missing.remove(rank)
    except OSError:
        return unproven
    return unproven if missing else "affine_injective"


def observed_depths(text,world,effective_beam,seconds_per_global_parent, *, exposure=None, solved=False, depth_limit=None):
    rank=0;starts={};done={};completed={}
    for line in text.splitlines():
        marker=re.fullmatch(r'\[rank (\d+)(?: stdout\.log)?\]',line)
        if marker:rank=int(marker[1]);continue
        if line.startswith('[rank ') or line=='[launcher]':rank=-1;continue
        if not 0<=rank<world:continue
        count=re.fullmatch(r'completed_depths=(\d+)',line)
        if count:
            completed[rank]=int(count[1])
        if line.startswith('runtime_depth_start='):
            fields=dict(p.split('=',1) for p in line.split() if '=' in p)
            key=(int(fields['runtime_depth_start']),rank)
            if key in starts:raise ValueError('duplicate runtime depth start')
            starts[key]=int(fields['frontier_size'])
        if line.startswith('runtime_depth_done='):
            fields=dict(p.split('=',1) for p in line.split() if '=' in p)
            key=(int(fields['runtime_depth_done']),rank)
            if key in done:raise ValueError('duplicate runtime depth completion')
            value=float(fields['depth_sec'])
            if not math.isfinite(value) or value<=0:raise ValueError('invalid complete depth duration')
            done[key]=value
    reports=[]
    partial=[]
    balanced=True
    for depth in sorted({d for d,r in done}):
        keys=[(depth,r) for r in range(world)]
        if any(k not in starts or k not in done for k in keys):continue
        parents=sum(starts[k] for k in keys)
        if exposure is not None:
            from .inference_replay import quota
            # The timing model uses this exact layout. A maximum alone
            # cannot establish which physical ranks paid for the tails.
            balanced &= all(starts[k] == quota(parents, world, k[1]) for k in keys)
        if parents != effective_beam:
            if exposure is not None:
                present = [starts[k] for k in keys]
                if min(present) < 0 or parents > effective_beam:
                    raise ValueError('invalid rank frontier counts')
                if parents:
                    partial.append((parents, max(present), max(done[k] for k in keys)))
            continue
        full=max(done[k] for k in keys);reference=parents*seconds_per_global_parent
        reports.append({'depth':depth,'parents':parents,'full_step_seconds':full,
            'stream1_reference_seconds':reference,'throughput_loss_fraction':1-reference/full,
            'measurement_scope':'observed full depth versus normalized inference curve; not matched frontier inference'})
    if exposure is not None:
        # Terminal parsing succeeded. Early solution detection can stop after
        # expansion and before publication, so that last step earns no credit.
        levels = {d for d, _ in starts}
        complete = balanced and bool(levels) and min(levels) == 0 and max(levels) + 1 == len(levels)
        if complete:
            expected = {(d, r) for d in levels for r in range(world)}
            without_tail = expected - {(max(levels), r) for r in range(world)}
            complete = (starts.keys() == expected and
                        (done.keys() == expected or (solved and done.keys() == without_tail)))
        # A missing contiguous suffix can otherwise look like a shorter
        # successful search, even when all workers lost the same depths.
        if completed:
            complete = complete and completed == {r: len(levels) for r in range(world)}
        elif depth_limit is not None and not solved:
            complete = complete and len(levels) == depth_limit
        exposure["complete"] = complete
        if complete and partial:
            exposure["partial"] = tuple(partial)
    return reports
