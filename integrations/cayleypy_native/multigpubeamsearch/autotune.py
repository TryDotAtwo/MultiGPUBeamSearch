"""Bounded inference-first calibration; downstream tuning uses the frozen winner."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from collections import deque
import subprocess
import time

from .calibration_stats import Measurement, estimate, select
from .inference_observations import timing_samples, valid_readings
from .errors import NativeBackendError
from .models import verify_prepared_model
from .build import file_sha256
from .inference_admission import cohort_reserve, matches_probe_work
from .inference_domain import MAX_PROBE_BATCH, probe_domain
from .calibration_telemetry import CalibrationTelemetry, verified_telemetry


def _python_coarse_batches(cap):
    """Compatibility policy for Python-only and older Rust extensions."""
    if type(cap) is not int or not 1 <= cap <= MAX_PROBE_BATCH:
        raise ValueError(f'inference cap must be in [1,{MAX_PROBE_BATCH}]')
    # Start with one dispatch for the actual parent workload. Bisect
    # toward one row, preserving an odd final row in the larger half.
    values = [cap]
    while values[-1] > 1:
        values.append((values[-1] + 1) // 2)
    return values


def coarse_batches(cap):
    if type(cap) is not int or not 1 <= cap <= MAX_PROBE_BATCH:
        raise ValueError(f'inference cap must be in [1,{MAX_PROBE_BATCH}]')
    from .rust_control import inference_coarse_batches
    native = inference_coarse_batches(cap)
    return _python_coarse_batches(cap) if native is None else native

def _python_probe_time_allowance(records, default=12.0):
    """Compatibility formula for Python-only and older Rust extensions."""
    estimates = [10 * max(row['seconds']) + 3 for row in records if row.get('seconds')]
    return max(default, max(estimates, default=default))


def probe_time_allowance(records, default=12.0):
    from .rust_control import inference_probe_time_allowance

    native = inference_probe_time_allowance(records, default)
    return _python_probe_time_allowance(records, default) if native is None else native


def _python_select_inference(samples, *, baseline):
    """An invalid reference cannot disqualify a complete measured cohort."""
    rejected={}
    try:
        estimate(baseline,samples)
    except ValueError as error:
        rejected[baseline]=str(error)
        valid=[]
        for profile in sorted({row.profile for row in samples}-{baseline}):
            try:valid.append(estimate(profile,samples))
            except ValueError as candidate_error:rejected[profile]=str(candidate_error)
        if not valid:raise NativeBackendError('no stable complete inference candidate') from error
        baseline=min(valid,key=lambda row:(row.median,row.profile)).profile
    winner,other_rejected=select(samples,baseline=baseline)
    return winner,dict(rejected,**other_rejected)



def select_inference(samples, *, baseline, timing=None):
    from .rust_control import inference_select_compatible

    if timing is not None:
        from collections import Counter
        from .component_observations import RANGE_MINIMUM, RANGE_PROTOCOL
        from .calibration_stats import InferenceRange
        repeats = timing.get('inference_repeats')
        if (timing.get('inference_sample_protocol') != RANGE_PROTOCOL or type(repeats) is not int
                or repeats < RANGE_MINIMUM or not all(isinstance(r, InferenceRange) for r in samples)
                or set(Counter(r.profile for r in samples).values()) != {repeats}):
            raise ValueError("incomplete versioned inference sample")
        native = inference_select_compatible(samples, baseline, timing=timing)
    else:
        native = inference_select_compatible(samples, baseline)
    return _python_select_inference(samples, baseline=baseline) if native is None else native


def _python_refinement_batches(winner,cap,visited):
    """Compatibility policy for Python-only and older Rust extensions."""
    if type(winner) is not int or not 1 <= winner <= cap:
        raise ValueError('inference winner must fit its cap')
    # The midpoint minimizes the larger unobserved interval after a probe.
    # An unvisited coarse proposal must not bound an observed neighborhood.
    left = max((b for b in visited if 0 < b < winner), default=0)
    right = min((b for b in visited if winner < b <= cap), default=cap + 1)
    return [(lo + hi) // 2 for lo,hi in ((winner, right), (left, winner)) if hi - lo > 1]


def refinement_batches(winner,cap,visited):
    if type(winner) is not int or not 1 <= winner <= cap:
        raise ValueError('inference winner must fit its cap')
    from .rust_control import inference_refinement_batches
    native = inference_refinement_batches(winner,cap,visited)
    return _python_refinement_batches(winner,cap,visited) if native is None else native

def graph_samples(contract, count=None):
    """Cover position/label pairs with reachable rows, starting at the root.

    A gather with g[dst] == src carries the current label at src to dst.
    Each discovered pair needs only one witness, because carrying that
    label never depends on the other positions. Every appended row adds
    a new pair. With a full queue drain this covers all reachable pairs,
    not all joint inputs to a nonlinear network. With fewer available
    rows the common dispatch gets a deterministic prefix.
    """
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("a calibration cohort must contain the root")
    root = list(map(int, contract.start))
    rows = [root]
    if count == 1:
        return rows
    outgoing = [[] for _ in root]
    for gather in contract.generators:
        move = tuple(map(int, gather))
        for dst, src in enumerate(move):
            if src != dst:
                outgoing[src].append((move, dst))
    seen = [{label} for label in root]
    pending = deque((0, pos) for pos in range(len(root)))
    while pending:
        row, src = pending.popleft()
        state = rows[row]
        label = state[src]
        for move, dst in outgoing[src]:
            if label in seen[dst]:
                continue
            child = [state[j] for j in move]
            child_id = len(rows)
            rows.append(child)
            if len(rows) == count:
                return rows
            for pos, value in enumerate(child):
                if value not in seen[pos]:
                    seen[pos].add(value)
                    pending.append((child_id, pos))
    return rows


def calibration_signature(contract,model,runtime,devices,beam_width):
    import torch
    try:
        topology=subprocess.run(['nvidia-smi','topo','-m'],capture_output=True,text=True,timeout=10,check=True).stdout
        if not topology.strip():topology='unavailable'
    except (OSError,subprocess.SubprocessError):topology='unavailable'
    try:
        hardware=subprocess.run(['nvidia-smi','--query-gpu=uuid,driver_version,power.limit',
            '--format=csv,noheader'],capture_output=True,text=True,timeout=10,check=True).stdout
    except (OSError,subprocess.SubprocessError):hardware='unavailable'
    import platform
    return {'schema':10,'search_policy':'launch-bisection-v1','graph':contract.graph_hash,'models':model.artifact_hash,
            'inference_backend':runtime.build_metadata.get('inference_backend','cutlass'),
            'runner':runtime.build_metadata['binary_sha256'],
            'probe':runtime.build_metadata.get('calibration_binary_sha256'),
            'probe_protocol':runtime.build_metadata.get('calibration_protocol','oneshot'),
            **{k: runtime.build_metadata[k] for k in (
                'inference_key_protocol', 'inference_executor', 'inference_readout',
                'inference_sample_protocol', 'inference_repeats')
                if k in runtime.build_metadata},
            **({'growth_depth_protocol':runtime.build_metadata['growth_depth_protocol']}
               if 'growth_depth_protocol' in runtime.build_metadata else {}),
            'gpu_properties':[str(torch.cuda.get_device_properties(d)) for d in devices],
            'device_indices':list(devices),'world_size':len(devices),'torch':torch.__version__,
            'cuda':torch.version.cuda,'topology_sha256':hashlib.sha256(topology.encode()).hexdigest(),
            'hardware_sha256':hashlib.sha256(hardware.encode()).hexdigest(),
            'gpu_uuids':[str(getattr(torch.cuda.get_device_properties(d),'uuid','unavailable')) for d in devices],
            'host':{'machine':platform.machine(),'processor':platform.processor()},
            'requested_beam_width':beam_width,
            'precision':(getattr(model, 'manifest', {}).get('dtype', 'fp16') + '/fp32')}


def free_memory_snapshot(signature):
    """Selected UUIDs only, without creating additional CUDA contexts."""
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=uuid,memory.free',
            '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
        observed={}
        for line in result.stdout.splitlines():
            uuid,free=line.split(',')
            observed[uuid.strip().lower().removeprefix('gpu-')]=int(free.strip())
        uuids=[value.lower().removeprefix('gpu-') for value in signature['gpu_uuids']]
        if len(set(uuids))!=signature['world_size']:return None
        return {uuid:observed[uuid] for uuid in uuids}
    except (OSError,subprocess.SubprocessError,KeyError,TypeError,ValueError):return None


def _python_capacity_cache_decision(previous, current):
    if (not isinstance(previous,dict) or not isinstance(current,dict) or not previous
            or previous.keys() != current.keys()):
        return False
    # Every observed increase may make a rejected allocation viable.
    return all(type(current[u]) is int and type(previous[u]) is int and
               0 <= current[u] <= previous[u] for u in previous)


def capacity_cache_reusable(data, signature):
    if not data.get('capacity_limited_search'):
        return True
    previous = data.get('initial_free_memory_mib')
    current = free_memory_snapshot(signature)
    from .rust_control import inference_capacity_cache_reusable

    if not _python_capacity_cache_decision(previous, current):
        return False  # Older wheels accept a positive delta.
    native = inference_capacity_cache_reusable(previous, current)
    return native is None or native


def _bind_same_probe(prior, signature, candidates, parents):
    """Reuse one live inference sweep only when K changes no helper input.

    The caller keeps the graph, model, executable and environment fixed during
    this sizing call. No stale/on-disk profile or width-specific proposal is
    relabelled. The real runner still admits every rank at the new K.
    """
    if (not prior or prior.get('cache_hit') is not False
            or prior.get('shared_proposal') is not False
            or prior.get('capacity_limited_search') is not False
            or prior.get('rejected') != {} or prior.get('coarse_candidates') != candidates
            or signature.get('capacity_bootstrap_only') is not False):
        return None
    old = prior.get('signature', {})
    if (dict(old, requested_beam_width=signature['requested_beam_width']) != signature
            or not valid_cached_profile(prior, old, signature['max_batch'])):
        return None
    visited = set(prior.get('measured_candidates', ()))
    planned = set(candidates).union(prior.get('refinement_candidates', ()))
    # An initial cohort supplies a control. Its permission to explore is
    # never cached: resolve the actual K and price challengers on every call.
    if prior.get('measurement_scope') == 'initial_control':
        if visited != {prior['parent_batch']} or not visited <= planned:
            return None
    elif visited != planned:
        return None
    if any(row.get('parents') != parents for row in prior['records']):
        return None
    return dict(prior, signature=signature, probe_reuse={
        'source_requested_beam': old['requested_beam_width'],
        'parents_per_rank': parents, 'workspace_capacity': signature['probe_capacity'],
        'original_wall_seconds': prior['calibration_wall_seconds'],
        'original_process_starts': prior['probe_process_starts']},
        calibration_wall_seconds=0., probe_process_starts=0)


def _probe_inputs(base, contract, domain, beam_width, world, capacity_bootstrap, pair):
    """Reuse the hardware identity only inside the same prepared search."""
    signature = dict(base)
    if signature.get('world_size') != world or signature.get(
            'requested_beam_width', beam_width) != beam_width:
        raise ValueError('incompatible inference request')
    for key in ('paired_batches', 'paired_counts', 'eager_dispatch_counts'):
        signature.pop(key, None)
    signature['inference_domain']=dict(domain)
    # The helper chooses its own projection while measuring. Check it
    # against the caller's current control on each read, including caches
    # written before this binding was carried through the proposal.
    signature['inference_domain'].pop('paired_reference', None)
    quotas = signature['inference_domain'].pop('eager_quotas', None)
    max_batch=domain['probe_cap']
    signature['max_batch']=max_batch
    signature['capacity_bootstrap_only']=capacity_bootstrap
    workspace_capacity=min(max_batch,max(1,(beam_width+world-1)//world))
    signature['probe_capacity']=workspace_capacity
    sample_capacity = workspace_capacity
    if pair is not None:
        from .inference_extension import comparison_counts
        if not (len(pair) == 2 and min(pair) > 0 and pair[0] != pair[1]
                and max(pair) == workspace_capacity
                and not capacity_bootstrap):
            raise ValueError('invalid common inference comparison')
        # Compare only rows that both batch sizes can represent.
        sample_capacity = min(pair)
        if quotas is not None:
            from .inference_eager import PROTOCOL, missing_counts
            if (signature.get('eager_dispatch_protocol') != PROTOCOL
                    or any(type(n) is not int or not 0 < n <= (beam_width+world-1)//world for n in quotas)):
                raise ValueError('invalid eager quota request')
            signature['eager_dispatch_counts'] = missing_counts(quotas, pair)
        counts = comparison_counts(beam_width, world, pair, quotas=quotas or ())
        signature['paired_batches'] = list(pair)
        signature['paired_counts'] = counts
    states = graph_samples(contract, sample_capacity)
    signature['sample_policy'] = 'position-label-witness-v1'
    signature['sample_rows'] = len(states)
    signature['states_sha256']=hashlib.sha256(json.dumps(states,separators=(',',':')).encode()).hexdigest()
    parents=workspace_capacity
    signature['probe_parents']=parents
    return signature, states


def _profile_file(options, signature):
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    pair = signature.get('paired_batches')
    prefix = f'pair-{pair[0]}-{pair[1]}-' if pair else ''
    return options.cache_dir/'profiles'/f'{prefix}{key}.json'


def cached_targets(options, batch):
    """Names are hints only. The actual read must pass the complete signature."""
    try:
        prefix = f'pair-{batch}-'
        return {int(p.name.split('-')[2])
                for directory in ('profiles', 'inference-key-mismatches')
                for p in (options.cache_dir/directory).glob(prefix+'*.json')
                if p.name.split('-')[2].isdigit()}
    except (ValueError, OSError):
        return set()


def _cached(cache, signature, pair, *, reference=None):
    try:
        data = json.loads(cache.read_text())
        if not isinstance(data, dict) or not valid_cached_profile(data, signature, signature['max_batch']):
            return None
        old = data.get('comparison_forecast')
        if (pair is not None and isinstance(old, dict)
                and old.get('kind') == 'native_cuda_graph_largest_rank_replay_forecast'):
            # Preserve the signed raw measurements. The older derived
            # winner charged the largest quota to every rank, including
            # slower devices with fewer jobs. Reprice only in memory.
            from .inference_purchase import reprice_legacy_pair
            data = reprice_legacy_pair(data, pair)
            if data is None:
                return None
        if pair is None or valid_comparison(data, pair, reference=reference):
            # A paired decision must be complete at both sizes. A partial
            # pressure-limited sweep cannot provide that evidence offline.
            if pair is not None and data.get('capacity_limited_search'):
                return None
            if capacity_cache_reusable(data, signature):
                return dict(data, cache_hit=True)
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def _write_cache(target, payload, *, deadline=None):
    from uuid import uuid4
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.'+uuid4().hex+'.tmp')
    try:
        temporary.write_text(payload)
        if deadline is None or time.monotonic() < deadline:
            temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _mismatch_file(options, signature, reference):
    # The timing cache deliberately omits the control projection. A
    # counterexample is only useful for that exact ordered comparison.
    path = _profile_file(options, dict(signature, paired_reference=reference))
    return options.cache_dir/'inference-key-mismatches'/path.name


def cached_comparison(base, contract, options, beam_width, devices, pair, domain, *,
                      include_mismatch=False):
    """Replay exact evidence without GPU setup or a new timing allowance."""
    signature, _ = _probe_inputs(base, contract, domain, beam_width, len(devices), False, pair)
    reference = domain.get('paired_reference')
    hit = _cached(_profile_file(options, signature), signature, pair, reference=reference)
    if hit is not None or not include_mismatch or reference is None:
        return hit
    from .inference_extension import KeyMismatch
    try:
        row = json.loads(_mismatch_file(options, signature, reference).read_text())
        if (row['signature'] != signature or row['reference'] != reference
                or row['moves'] != contract.move_count):
            return None
        diff = KeyMismatch(**row['witness'])
        if not diff.valid_for(signature, contract.move_count):
            return None
        # The native helper can reselect its folded projection on every
        # invocation. A different target mask could change the offending
        # key. Only suppress a fixed target or a conflict in the control.
        if (row['target']['executors'] == reference['executors']
                and (diff.batch == pair[0] or row['target']['folded'] is None)):
            return diff
    except (KeyError, TypeError, ValueError, OSError):
        pass
    return None


def tune_inference(contract,model,runtime,options,devices,beam_width,run_dir,environment,*,
                   capacity_bootstrap=False, live_probe=None, domain=None, pair=None,
                   pair_base=None, trial_deadline=None, recovery_batch=None, recovery_base=None,
                   forward_depth_limit=None, unresolved_width_ceiling=None):
    """Use the actual ensemble executable, all selected GPUs, and graph states.

    Cache hits retain complete source-bound measurement evidence. The native
    planner still admits every downstream configuration against current free
    memory; a calibration record never bypasses that admission.
    """
    from .backend import _stop_process_tree
    started = time.monotonic()
    if (pair is not None and live_probe is not None) or (pair is None and pair_base is not None):
        raise ValueError('invalid comparison source')
    recovering = recovery_batch is not None
    if recovering != (recovery_base is not None) or (recovering and (
            pair is not None or capacity_bootstrap or live_probe is not None
            or trial_deadline is None)):
        raise ValueError('invalid fixed-width recovery request')
    helper=runtime.runner.parent/runtime.build_metadata.get('calibration_binary_name','stream1_ensemble_benchmark')
    if not helper.is_file() or file_sha256(helper)!=runtime.build_metadata.get('calibration_binary_sha256'):
        raise NativeBackendError('verified Stream1 calibration executable is required for autotuning')
    verify_prepared_model(model,contract)
    base = recovery_base if recovering else pair_base
    if base is None:
        base = calibration_signature(contract, model, runtime, devices, beam_width)
        if runtime.build_metadata.get('eager_dispatch_protocol'):
            base['eager_dispatch_protocol'] = runtime.build_metadata['eager_dispatch_protocol']
    if domain is None:
        domain=probe_domain(contract,model,runtime,options,devices,bootstrap=capacity_bootstrap)
    signature, states = _probe_inputs(base, contract, domain, beam_width, len(devices), capacity_bootstrap, pair)
    reference = domain.get('paired_reference') if pair is not None else None
    max_batch = signature['max_batch']
    parents = workspace_capacity = signature['probe_parents']
    if recovering:
        # Shrink the allocator workspace alone. Preserve the input states,
        # helper, device order and the timed parent workload of this search.
        if (signature != recovery_base or type(recovery_batch) is not int
                or not 1 <= recovery_batch <= workspace_capacity
                or signature['probe'] != runtime.build_metadata['calibration_binary_sha256']
                or signature['device_indices'] != list(devices)):
            raise ValueError('invalid recovery probe binding')
        workspace_capacity = signature['probe_capacity'] = recovery_batch
    else:
        cache = _profile_file(options, signature)
        hit = _cached(cache, signature, pair, reference=reference)
        if hit is not None:
            return hit
    if pair is not None:
        from .inference_extension import keys_agree, matches_reference
        counts = signature['paired_counts']
    capacity_limited=False
    directory=Path(run_dir)/'calibration';directory.mkdir(exist_ok=False)
    probe_dir=directory/'inputs';probe_dir.mkdir()
    if model.backend=='ensemble':
        manifest=dict(model.manifest['ensemble'])
        manifest['models']=[dict(entry,weights_dir=str(model.weights_dir/entry['weights_dir'])) for entry in manifest['models']]
    else:
        manifest={'weights_dir':str(model.weights_dir)}
    if pair is not None and 'eager_dispatch_counts' in signature:
        manifest['eager_dispatch_counts'] = signature['eager_dispatch_counts']
    manifest['calibration_states']=states
    manifest['generators']=[list(x) for x in contract.generators]
    (probe_dir/('ensemble.json' if model.backend=='ensemble' else 'calibration.json')).write_text(json.dumps(manifest))
    cap=min(max_batch,max(1,(beam_width+len(devices)-1)//len(devices)))
    if recovering:
        candidates = [recovery_batch]
    elif pair is not None:
        candidates=list(pair)
    else:
        candidates = coarse_batches(cap)
    baseline=candidates[0]
    from .shared_profiles import lookup
    shared = None if capacity_bootstrap or pair is not None or recovering else lookup(
        contract, model, runtime, options, devices, beam_width)
    shared_batch = shared['inference']['parent_batch'] if shared else None
    if shared_batch is not None and shared_batch <= cap:
        candidates = [shared_batch] + [value for value in candidates if value != shared_batch]
    else:
        shared = None
        shared_batch = None
    shared_used = False
    coarse_candidates=list(candidates)
    refined=[]
    def publish(data):
        # A rebound sweep is also an exact-width result. The original owner
        # paid for it once. Persist the target key with its provenance so a
        # later explicit K does not have to pay again.
        payload=json.dumps(data,indent=2)
        (directory/'inference-selection.json').write_text(payload)
        if recovering:
            # Admission evidence belongs to this run, never the ordinary sweep cache.
            return data
        # Cache measurements. The caller re-prices any remaining alternatives.
        _write_cache(cache, payload)
        return data

    if live_probe is not None and shared is None:
        same=_bind_same_probe(live_probe,signature,coarse_candidates,parents)
        if same is not None:
            return publish(same)
    deadline = started + options.calibration_seconds
    if trial_deadline is not None:
        deadline = min(deadline, trial_deadline)
    if pair is not None and time.monotonic() >= deadline:
        raise TimeoutError('comparison preparation exhausted its allowance')
    if recovering and time.monotonic() >= deadline:
        raise TimeoutError('fixed-width recovery preparation timed out, feasibility undetermined')
    initial_free_memory = free_memory_snapshot(signature) if pair is None and not recovering else None
    probe_times = {}
    samples=[];records=[];rejected={};reserves={};telemetry_records={}
    probe_environment=dict(environment)
    probe_environment.pop('MGB_INFERENCE_COMPARE_COUNTS', None)
    if pair is not None:
        probe_environment['MGB_INFERENCE_COMPARE_COUNTS']=json.dumps(counts)
    # A prior admitted batch must not size the next calibration's lane arena.
    # The helper's explicit capacity argument owns that arena instead.
    probe_environment.pop('BEAM_ENSEMBLE_INFERENCE_MICRO',None)
    from .calibration_session import EnsembleProbePool
    pool=EnsembleProbePool(helper,probe_dir,workspace_capacity,parents,len(devices),probe_environment,directory,deadline) if (
        runtime.build_metadata.get('calibration_protocol')=='json-session-v1') else None
    try:
        for index,batch in enumerate(candidates):
            probe_start=time.monotonic()
            if probe_start >= deadline:
                break
            candidate_deadline=deadline
            processes=[];rows=[];capacity_failures=[]
            startup = getattr(pool, 'startup_seconds', 0.)
            telemetry=CalibrationTelemetry()
            telemetry.__enter__()
            worker_start = time.monotonic()
            try:
                if pool is not None:
                    rows,failures=pool.measure(batch,parents,candidate_deadline)
                    if failures:rejected[str(batch)]='; '.join(failures)
                    capacity_failures = [
                        (failure.partition(': ')[2].startswith('CUDA capacity rejected') and
                         'did not acknowledge readiness' not in failure)
                        if recovering else 'CUDA capacity rejected' in failure
                        for failure in failures]
                else:
                    for rank in range(len(devices)):
                        path=directory/f'batch-{batch}-rank-{rank}.log'
                        log=path.open('wb')
                        command=[str(helper),str(probe_dir),str(batch),str(parents),str(rank)]
                        try:
                            process=subprocess.Popen(command,env=probe_environment,stdout=log,stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,start_new_session=True)
                        except Exception:
                            log.close()
                            raise
                        processes.append((rank,process,log,path))
                    for rank,process,log,path in processes:
                        try:
                            code = process.wait(timeout=max(
                                0., candidate_deadline-time.monotonic()))
                        except subprocess.TimeoutExpired as error:
                            if recovering:
                                raise TimeoutError('fixed-width inference probe timed out') from error
                            _stop_process_tree(process)
                            code = -1
                        log.close()
                        parsed=[]
                        for line in path.read_text(errors='replace').splitlines():
                            try:
                                row=json.loads(line)
                                if 'seconds' in row:parsed.append(row)
                            except ValueError:pass
                        if (code or len(parsed)!=1 or not parsed[0].get('correctness_passed')
                                or parsed[0].get('device') != rank or parsed[0].get('batch') != batch
                                or not matches_probe_work(signature, batch, parsed)
                                or parsed[0].get('numeric_error') or not valid_readings(parsed[0])):
                            from .calibration_session import cuda_capacity_rejection
                            # A malformed receipt cannot become a memory error
                            # because the same log also mentions CUDA OOM.
                            capacity_failures.append(bool(code) and (not recovering or not parsed)
                                and cuda_capacity_rejection(path.read_text(errors='replace')))
                            if recovering:
                                reason = ('CUDA capacity rejected' if capacity_failures[-1]
                                          else 'failed inference receipt or execution')
                                prior = rejected.get(str(batch), '')
                                rejected[str(batch)] = (prior + f' rank {rank}: {reason}').strip()
                            else:
                                rejected[str(batch)] = f'rank {rank} failed admission or timed out'
                            continue
                        rows.append(parsed[0])
            finally:
                for _,process,log,_ in processes:
                    if process.poll() is None:_stop_process_tree(process)
                    log.close()
                worker = time.monotonic() - worker_start
                telemetry.__exit__()
                telemetry_records[str(batch)]=telemetry.receipt()
            (directory/f'batch-{batch}-receipt.json').write_text(json.dumps({
                'signature':signature,'batch':batch,'rank_measurements':rows,
                'gpu_telemetry':telemetry_records[str(batch)],
                'failure':rejected.get(str(batch))},indent=2))
            if rows and not matches_probe_work(signature, batch, rows):
                raise NativeBackendError('inference helper returned another workload or scorer')
            records.extend(rows)
            if recovering:
                failure = rejected.get(str(batch), 'incomplete recovery rank cohort')
                if time.monotonic() >= deadline or (pool and 'timed out' in failure):
                    raise TimeoutError('fixed-width recovery timed out, feasibility undetermined')
                if capacity_failures or len(rows) != len(devices):
                    if capacity_failures and all(capacity_failures):
                        from .beam_capacity import CapacityRejected
                        raise CapacityRejected(failure)
                    raise NativeBackendError(failure)
            if any(capacity_failures):capacity_limited=True
            if len(rows)==len(devices):
                telemetry_verified=verified_telemetry(telemetry_records[str(batch)],signature)
                if not telemetry_verified:
                    rejected[str(batch)]='GPU telemetry missing, incomplete or throttled'
                    if recovering:
                        raise NativeBackendError(rejected[str(batch)])
                samples.extend(timing_samples(signature,rows,batch,parents*len(devices),
                                              throttled=not telemetry_verified))
                reserves[str(batch)]=cohort_reserve(rows)
                try:
                    estimate(str(batch), samples)
                except ValueError:
                    pass
                else:
                    wall = time.monotonic() - probe_start
                    launch = getattr(pool, 'startup_seconds', 0.) - startup
                    probe_times[str(batch)] = dict(wall_seconds=wall,
                        worker_seconds=worker, startup_seconds=launch,
                        timed_seconds=max(sum(row['seconds']) for row in rows))
                    if shared is not None and index==0 and batch==shared_batch:
                        shared_used=True
                    # A paid comparison owns both shapes. Otherwise a
                    # complete all-rank control finishes mandatory work.
                    # The caller prices matched alternatives at the resolved
                    # width, on cache hits as well as after cold admission.
                    if pair is None:
                        break
            elif capacity_failures and all(capacity_failures):
                if pair is not None:
                    break
                if not probe_times:
                    # A shape-dependent workspace can be nonmonotone. Try
                    # smaller shapes first and retain all untested proposals.
                    pending=candidates[index+1:]
                    small=sorted((v for v in pending if v<batch),reverse=True)
                    smallest=min(candidates[:index+1])
                    if not small and smallest>1:
                        small=[smallest//2]
                    candidates[index+1:]=small+[v for v in pending if v>=batch]
                    coarse_candidates=list(candidates)
            elif batch==baseline and not (shared is not None and index==0):
                raise NativeBackendError('baseline inference calibration failed; see '+str(directory))
    finally:
        if pool is not None:
            capacity_limited |= getattr(pool,'workspace_limited',False)
            pool.close()
    if recovering and time.monotonic() >= deadline:
        raise TimeoutError('fixed-width recovery timed out, feasibility undetermined')
    if pair is not None and set(str(n) for n in pair) != {row.profile for row in samples}:
        return {'comparison_status':'incomplete', 'rejected':rejected, 'signature':signature}
    winner,stat_rejected=select_inference(samples,baseline=str(baseline),
        timing=signature if 'inference_sample_protocol' in signature else None)
    verify_prepared_model(model,contract)
    data={'shared_profile':shared if shared_used else None,
          'shared_profile_validated':shared_used, 'shared_proposal':shared is not None,
          'signature':signature,'phase':'inference_verified','parent_batch':int(winner.profile),
          'reserve_bytes':reserves[winner.profile],'estimate':winner.__dict__,
          'records':records,'rejected':rejected,'stat_rejected':stat_rejected,
          'gpu_telemetry':telemetry_records,
          'coarse_candidates':coarse_candidates,'refinement_candidates':refined,
          'calibration_wall_seconds':time.monotonic()-started,
          'probe_process_starts':pool.starts if pool is not None else len(records),
          'capacity_limited_search':capacity_limited,'initial_free_memory_mib':initial_free_memory,
          'probe_protocol':runtime.build_metadata.get('calibration_protocol','oneshot'),
          'pipeline_verified':False,'cache_hit':False,'measured_candidates':sorted({int(s.profile) for s in samples})}
    data['measurement_scope'] = ('recovery' if recovering else 'matched_pair' if pair else
                                 'capacity_readiness' if capacity_bootstrap else 'initial_control')
    data['probe_times'] = probe_times
    if pair is not None:
        witness = {}
        if not matches_reference(data, pair[0], reference):
            # A fresh measurement with a different control has no bearing
            # on this choice. Never publish it over a usable cache entry.
            data['comparison_status'] = 'reference_projection_changed'
            selected = pair[0]
        else:
            data['comparison_status'] = ('keys_equal' if keys_agree(
                probe_dir, devices, pair, contract.move_count, len(states), counts,
                deadline=deadline, witness=witness)
                else 'different_or_missing_keys')
            from .inference_purchase import measured_winner
            selected, forecast = measured_winner(data, pair)
            data['comparison_forecast'] = forecast
            if 'by_batch' not in forecast:
                data['comparison_status'] = forecast['kind']
                return data
        if selected != data['parent_batch']:
            data.update(parent_batch=selected, reserve_bytes=reserves[str(selected)],
                        estimate=estimate(str(selected), samples).__dict__)
        data['comparison_promoted'] = selected == pair[1]
        data['calibration_wall_seconds'] = time.monotonic() - started
        if time.monotonic() >= deadline:
            raise TimeoutError('comparison exceeded its allowance')
        if witness:
            data['key_mismatch'] = witness
            if reference is not None and not capacity_limited:
                from .inference_extension import reference_profile
                target = reference_profile(data, pair[1])
                conflict = dict(signature=signature, reference=reference, target=target,
                                moves=contract.move_count, witness=witness)
                _write_cache(_mismatch_file(options, signature, reference),
                             json.dumps(conflict), deadline=deadline)
            return data
        if not valid_comparison(data, pair):
            return data
    return publish(data)


def valid_comparison(data, pair, *, reference=None):
    if data.get('comparison_status') != 'keys_equal':
        return False
    from .inference_extension import matches_reference
    from .inference_purchase import measured_winner
    try:
        if (len(pair) != 2 or data['signature']['paired_batches'] != list(pair)
                or not matches_reference(data, pair[0], reference)):
            return False
        selected, forecast = measured_winner(data, pair)
        if 'by_batch' not in forecast or data['parent_batch'] != selected:
            return False
        return data.get('comparison_promoted', selected == pair[1]) is (selected == pair[1])
    except (TypeError, KeyError, ValueError):
        return False


def valid_cached_profile(data, signature, max_batch):
    """A batch value without all-rank measurement evidence is not a profile."""
    try:
        batch=data['parent_batch']
        if (data.get('signature')!=signature or data.get('phase')!='inference_verified'
                or type(batch) is not int or not 0<batch<=max_batch
                or type(data.get('reserve_bytes')) is not int or data['reserve_bytes']<=0):
            return False
        rows=[row for row in data['records'] if row['batch']==batch]
        if signature.get('schema', 0)>=3:
            telemetry=data['gpu_telemetry'][str(batch)]
            if signature.get('schema',0)>=6 and not verified_telemetry(telemetry,signature):
                return False
            if telemetry.get('throttled') is not False:
                return False
            if any(row.get('throttled') is not False
                   for sample in telemetry['samples'] for row in sample):
                return False
        world=signature['world_size']
        if len(rows)!=world or {row['device'] for row in rows}!=set(range(world)):
            return False
        if not matches_probe_work(signature,batch,rows):
            return False
        for row in rows:
            if row.get('correctness_passed') is not True or row.get('numeric_error')!=0:
                return False
            if type(row.get('torch_reserved_peak_bytes')) is not int or row['torch_reserved_peak_bytes']<0:
                return False
            if not valid_readings(row) or any(not math.isfinite(x) or x<=0 for x in row['seconds']):
                return False
        expected_reserve=cohort_reserve(rows)
        return data['reserve_bytes']==expected_reserve
    except (KeyError,TypeError,ValueError):
        return False
