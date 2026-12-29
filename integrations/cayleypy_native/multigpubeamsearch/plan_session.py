"""Persistent all-rank exact native memory planning with explicit ownership."""
from pathlib import Path
import time
import uuid
from .calibration_session import InferenceSession
from .beam_capacity import CapacityRejected
from .pipeline_profiles import shared_slot, validate_rank_plans


def _layout(plans):
    """The worker fixes the model and devices. Retain all layout fields, including K."""
    # Pinning an already chosen layout may change the descriptive defaults,
    # but does not instantiate another graph. Keep actual ABI fields by default.
    metadata = {'startup_overhead_bytes', 'gpu_headroom_bytes', 'gpu_budget_bytes',
                'preferred_sort_slots', 'preferred_staging_slots', 'preferred_ring_count',
                'resident_staging_slots', 'history_shared_available_bytes'}
    return [{k: v for k, v in row.items() if k not in metadata} for row in plans]


def _matches_execution(left, right):
    # A plan-only subprocess also prints counters outside the session schema.
    fields = ('WORLD_SIZE', 'LOCAL_RANK', 'GLOBAL_BEAM_WIDTH_EFFECTIVE', 'B_MICRO',
              'STREAM1_CONCURRENCY', 'SHARD_COUNT', 'SHARD_CAPACITY_CANDIDATES',
              'STREAM3_RING_SLOTS', 'RING_COUNT', 'STREAM4_BATCH_CANDIDATES',
              'STREAM4_ACTIVE_SORT_SLOTS', 'STREAM4_BATCH_ALIGNMENT', 'STREAM5_SHARED_SLOT',
              'frontier_state_capacity', 'estimated_required_device_bytes')
    return len(left) == len(right) and all(
        all(a.get(k) == b.get(k) for k in fields) for a, b in zip(left, right))


class NativePlanSession:
    def __init__(self, runner, environment, world, directory, *, deadline, puzzle_id=0):
        started=time.monotonic()
        self.sessions=[]
        self.supports_components=False
        self.startup = None
        self._observed_layout = None
        self._observe = False
        startup_modes = []
        slot_modes = []
        self._initial_slot = environment.get("BEAM_STREAM5_SHARED_SLOT")
        self._bound_slot = None
        self.inference_micro=environment.get('BEAM_ENSEMBLE_INFERENCE_MICRO')
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
        try:
            env=dict(environment, BEAM_CALIBRATION_PLAN_SESSION='1', BEAM_BENCHMARK_PLAN_ONLY='1',
                     BEAM_NCCL_RUN_ID='plan-session-'+uuid.uuid4().hex,
                     BEAM_NCCL_ID_FILE=str(directory/'nccl-id.bin'))
            for rank in range(world):
                rank_env=dict(env,RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE=str(world))
                self.sessions.append(InferenceSession(
                    [str(runner),str(puzzle_id),'1','1024',str(world),str(rank)],rank_env,
                    directory/f'rank-{rank}.log',deadline=deadline))
            capabilities=[]
            sample_modes=[]
            for rank,session in enumerate(self.sessions):
                ready=session.receive()
                if ready.get('ready') is not True or ready.get('rank')!=rank:
                    raise RuntimeError('native planning service did not acknowledge its rank')
                capabilities.append(ready.get('component_protocol')=='persistent-exact-capacity-v1')
                sample_modes.append(ready.get("component_sample_protocol"))
                if 'startup_protocol' in ready and ready['startup_protocol'] != 'cuda-setup-v1':
                    raise RuntimeError('unknown native startup protocol')
                startup_modes.append('startup_protocol' in ready)
                slot_modes.append(ready.get("shared_slot_binding") == 1)
            if any(slot_modes) and not all(slot_modes):
                raise RuntimeError("mixed Stream5 slot binding protocol")
            self._supports_slot_binding = all(slot_modes)
            if any(startup_modes) and not all(startup_modes):
                raise RuntimeError('mixed native startup protocol cohort')
            self._inherited_headroom = environment.get('BEAM_GPU_HEADROOM_BYTES')
            self._has_setup_protocol = all(startup_modes)
            self._can_observe = self._has_setup_protocol and self._inherited_headroom is None
            if any(capabilities) and not all(capabilities):raise RuntimeError('mixed native component service cohort')
            from .component_observations import RANGE_PROTOCOL
            if len(set(sample_modes)) != 1 or sample_modes[0] not in (None, RANGE_PROTOCOL):
                raise RuntimeError("incompatible component timing protocol")
            self.component_sample_protocol = sample_modes[0]
            self.supports_components=all(capabilities)
            self.startup_seconds=time.monotonic()-started
        except BaseException as error:
            logs=[Path(session.log.name) for session in self.sessions if hasattr(session,'log')]
            self.close()
            failures=[line.split('=',1)[1] for path in logs for line in path.read_text(errors='replace').splitlines()
                      if line.startswith('production_runner_error=')]
            if failures and all(message=='insufficient blend GPU reserve' for message in failures):
                raise CapacityRejected('native planner initialization rejected measured blend reserve') from error
            raise

    def arm_startup_measurement(self):
        """Measure the first usable layout on this target before sizing further."""
        self._observe = self._can_observe and self.startup is None

    def reuse_startup(self, capacity, beam):
        """Transfer only a matching measured deployment from the same invocation."""
        setup = capacity['startup']
        plans = capacity.get('plans')
        if (not self._can_observe or setup.get('beam') != beam or not plans
                or len(plans) != len(self.sessions)
                or any(p.get('GLOBAL_BEAM_WIDTH_EFFECTIVE') != beam or
                       p.get('gpu_headroom_bytes') != setup['headroom_bytes'] for p in plans)):
            return
        self.startup = {k: v for k, v in setup.items() if k != 'profile'}
        self._observed_layout = _layout(plans)
        self._observe = False

    def bind_exchange(self, plans):
        """Freeze the final admission for later component and deploy requests."""
        value = shared_slot(plans, self._initial_slot)
        if len(plans) > 1 and self._supports_slot_binding:
            if value is None:
                raise ValueError("missing negotiated STREAM5_SHARED_SLOT")
            if self._bound_slot is not None and self._bound_slot != value:
                raise ValueError("cannot rebind a deployed Stream5 slot")
            self._bound_slot = value

    def _query(self, beam, environment, measure):
        request = {'beam': beam, 'environment': environment}
        if measure:
            request['measure_startup'] = True
        for session in self.sessions:
            session.send_request(request)
        rows = [session.receive() for session in self.sessions]
        plans, failed = [], []
        charged = environment.get('BEAM_GPU_HEADROOM_BYTES', getattr(self, '_inherited_headroom', None))
        has_setup = getattr(self, '_has_setup_protocol', False)
        for rank, row in enumerate(rows):
            if not isinstance(row, dict):
                raise RuntimeError('invalid native planning response')
            if row.get('capacity_rejected') is True:
                if (row.get('admitted', False) is not False or 'plan' in row or
                        not isinstance(row.get('reason'), str)):
                    raise RuntimeError('contradictory native capacity rejection')
                failed.append(row['reason'])
                continue
            plan = row.get('plan')
            if (row.get('admitted') is not True or not isinstance(plan, dict)
                    or row.get('capacity_rejected', False) is not False):
                raise RuntimeError('native planner returned an invalid admission receipt')
            if ('LOCAL_RANK' in plan and (type(plan['LOCAL_RANK']) is not int or plan['LOCAL_RANK'] != rank)
                    or plan.get('WORLD_SIZE') != len(rows)):
                raise ValueError('native plan has the wrong communicator rank')
            if has_setup or 'final_history_entry_bytes' in plan:
                width = plan.get('final_history_entry_bytes')
                if (type(width) is not int or width not in ((32,) if len(rows) == 1 else (4, 8, 32))
                        or (plans and plans[0].get('final_history_entry_bytes') != width)):
                    raise ValueError('invalid native history storage layout')
            if has_setup or 'gpu_headroom_bytes' in plan:
                cost = plan.get('gpu_headroom_bytes')
                if (type(cost) is not int or not 0 <= cost < 1 << 64
                        or (charged is not None and cost != int(charged))
                        or (plans and plans[0].get('gpu_headroom_bytes') != cost)):
                    raise ValueError('invalid native setup charge')
            if has_setup and plan.get('GLOBAL_BEAM_WIDTH_EFFECTIVE') != beam:
                raise ValueError('native setup changed the requested beam')
            if measure:
                amount = plan.get('startup_overhead_bytes')
                if type(amount) is not int or not 0 <= amount < 1 << 64:
                    raise ValueError('invalid observed CUDA setup overhead')
            plans.append(plan)
        if failed:
            # One capacity refusal must not hide another worker's protocol error.
            for plan in plans:
                for key in ('GLOBAL_BEAM_WIDTH_EFFECTIVE', 'BEAM_WIDTH_ALIGNMENT', 'B_MICRO',
                            'SHARD_COUNT', 'STREAM4_BATCH_ALIGNMENT', 'WORLD_SIZE'):
                    if (type(plan.get(key)) is not int or plan[key] <= 0 or
                            plan[key] != plans[0][key]):
                        raise ValueError('invalid partial rank plan')
                required, budget = plan.get('estimated_required_device_bytes'), plan.get('gpu_budget_bytes')
                if (type(required) is not int or type(budget) is not int or not 0 <= required <= budget
                        or plan['GLOBAL_BEAM_WIDTH_EFFECTIVE'] < beam):
                    raise ValueError('invalid partial admission')
            raise CapacityRejected('; '.join(failed))
        validate_rank_plans(plans)
        expected = environment.get("BEAM_STREAM5_SHARED_SLOT", getattr(self, "_initial_slot", None))
        if expected is not None or getattr(self, "_supports_slot_binding", False):
            received = shared_slot(plans, expected)
            if received is None and getattr(self, "_supports_slot_binding", False):
                raise ValueError("missing negotiated STREAM5_SHARED_SLOT")
        if plans[0]['GLOBAL_BEAM_WIDTH_EFFECTIVE'] < beam:
            raise ValueError('native planner shrank requested frontier')
        return plans

    def admit(self, beam, environment):
        environment = self._environment(environment)
        measure = getattr(self, '_observe', False) and 'BEAM_GPU_HEADROOM_BYTES' not in environment
        plans = self._query(beam, environment, measure)
        if not measure:
            return plans
        self._record_startup(beam, plans)
        return self._query(beam, self._environment(environment), False)

    def _record_startup(self, beam, plans):
        observed = [p['startup_overhead_bytes'] for p in plans]
        # Keep per-rank high water across observed layouts in this session.
        # A cheaper upload must not reopen an already rejected geometry.
        previous = self.startup
        peaks = observed if previous is None else [
            max(a, b) for a, b in zip(previous['measured_by_rank'], observed, strict=True)]
        self.startup = dict(beam=beam, measured_by_rank=peaks, headroom_bytes=max(peaks))
        if previous is not None:
            self.startup.update(final_by_rank=observed,
                                observations=previous.get('observations', 1) + 1)
        self._observed_layout = _layout(plans)
        self._observe = False

    def confirm_startup(self, beam, environment, plans):
        """Upload only the terminal allocation, unless it was already observed."""
        if self.startup is None:
            return plans  # legacy worker or explicit reserve
        if any(p['gpu_headroom_bytes'] != self.startup['headroom_bytes'] for p in plans):
            # A later rejected proposal also contributes its observed peak.
            plans = self.admit(beam, environment)
        while self._observed_layout != _layout(plans):
            env = self._environment(environment)
            measured = self._query(beam, env, True)
            if _layout(measured) != _layout(plans):
                raise ValueError('native setup changed layout for an identical request')
            charged = self.startup['headroom_bytes']
            self._record_startup(beam, measured)
            if self.startup['headroom_bytes'] == charged:
                break
            # A larger charge can select different graphs at the very same K.
            # Each further upload requires a strict increase within finite VRAM.
            plans = self.admit(beam, environment)
        return plans

    def confirm_choice(self, beam, request, plans, *, runner, environment, directory, deadline):
        """Bind a changed cache or component choice to production startup.

        Optional probes may have released the worker, disabled the solved
        neighborhood or used fixture-only history. Only the real control
        environment transfers. Roll a failed proposal back to the control.
        """
        from contextlib import nullcontext
        if self.startup is None or _matches_execution(self._observed_layout, plans):
            return plans
        previous = self.startup, self._observed_layout
        launch = dict(environment)
        launch.pop('BEAM_GPU_HEADROOM_BYTES', None)  # this is our measured cost
        retained = bool(self.sessions)
        holder = nullcontext(self) if retained else NativePlanSession(
            runner, launch, len(plans), directory / 'deployment', deadline=deadline)
        with holder as worker:
            if not worker._can_observe:
                raise ValueError('native setup capability changed before deployment')
            worker.startup, worker._observed_layout = previous
            try:
                proposed = plans if retained else worker.admit(beam, request)
                if not _matches_execution(plans, proposed):
                    raise CapacityRejected('production launch changed the measured plan')
                actual = worker.confirm_startup(beam, request, proposed)
                if not _matches_execution(plans, actual):
                    raise CapacityRejected('loaded graph budget changed the measured plan')
            except BaseException:
                self.startup, self._observed_layout = previous
                raise
            self.startup, self._observed_layout = worker.startup, worker._observed_layout
        environment['BEAM_GPU_HEADROOM_BYTES'] = str(self.startup['headroom_bytes'])
        return actual

    def set_deadline(self, deadline):
        """Rebind the retained owner to the downstream phase's bounded budget."""
        import math
        if not math.isfinite(deadline) or deadline <= time.monotonic():
            raise ValueError('planning phase deadline must be finite and in the future')
        for session in self.sessions:session.deadline=deadline

    def _environment(self,environment):
        environment=dict(environment)
        if 'BEAM_GPU_HEADROOM_BYTES' in environment:
            raise ValueError('planner cannot tune the device reserve')
        key = "BEAM_STREAM5_SHARED_SLOT"
        bound = getattr(self, "_bound_slot", None)
        fixed = bound if bound is not None else getattr(self, "_initial_slot", None)
        if key in environment and environment.pop(key) != fixed:
            raise ValueError("planner cannot tune the bound Stream5 slot")
        if bound is not None and bound != self._initial_slot:
            environment[key] = bound
        if 'BEAM_ENSEMBLE_INFERENCE_MICRO' in environment:
            if environment.pop('BEAM_ENSEMBLE_INFERENCE_MICRO')!=self.inference_micro:
                raise ValueError('planner cannot change the frozen model inference microbatch')
        if getattr(self, 'startup', None) is not None:
            environment['BEAM_GPU_HEADROOM_BYTES'] = str(self.startup['headroom_bytes'])
        return environment

    def measure_components(self,beam,environment):
        if not self.supports_components:raise RuntimeError('native component session unsupported')
        environment=self._environment(environment)
        for session in self.sessions:
            session.send_request({'beam':beam,'environment':environment,'prepare_component':True})
        ready=[session.receive() for session in self.sessions]
        if any(row.get('prepared') is not True or row.get('rank')!=rank for rank,row in enumerate(ready)):
            for session in self.sessions:session.send_request({'cancel_component':True})
            for session in self.sessions:session.receive()
            raise ValueError('component allocation was not prepared on every rank')
        # Two-phase protocol: no rank enters NCCL until every allocation succeeded.
        for session in self.sessions:session.send_request({'run_component':True})
        return [session.receive() for session in self.sessions]

    def close(self):
        sessions,self.sessions=self.sessions,[]
        failure=None
        for session in sessions:
            try:session.close()
            except Exception as error:
                if failure is None:failure=error
        if failure is not None:raise failure

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
