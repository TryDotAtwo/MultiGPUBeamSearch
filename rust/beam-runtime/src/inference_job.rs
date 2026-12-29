//! Complete calibration request: bounds, input preparation, cache and execution.
use crate::{
    artifacts::{self, Artifact},
    calibration::Environment,
    inference::{InferencePool, PoolConfig, Protocol},
    inference_comparison::{counts, eager_dispatch_counts, valid_pair},
    inference_tuning::{ProbeScope, TuneConfig, INFERENCE_TRIAL_POLICY},
    profile_cache, telemetry, Error, Result,
};
use beam_core::{config::NativeOptions, search::PermutationGraph};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, VecDeque},
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
pub const POLICY: &str = "rust-calibration-owner-v7";
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub options: NativeOptions,
    pub graph: PermutationGraph,
    pub helper: Artifact,
    pub artifacts: Vec<Artifact>,
    pub probe_manifest: Value,
    pub ensemble: bool,
    pub signature: Value,
    pub beam_width: u64,
    pub protocol: Protocol,
    pub capacity_bootstrap: bool,
    #[serde(default)]
    pub probe_pair: Option<[u64; 2]>,
    #[serde(default)]
    pub probe_start: Option<Vec<u8>>,
    pub run_dir: PathBuf,
    pub environment: Environment,
    pub shared_profile: Option<Value>,
}
pub struct Prepared {
    pub signature: Value,
    pub key: String,
    pub samples: Vec<Vec<u8>>,
    pub capacity: u64,
    pub cap: u64,
    pub parents: u64,
    pub world: u32,
    pub devices: Vec<u32>,
    pub uuids: Vec<String>,
    pub shared_batch: Option<u64>,
}
/// Keep one reachable witness per new (position, label), sharing a row
/// across all discoveries it makes. Draining the queue closes these pairs
/// under every generator. It does not enumerate joint states.
fn graph_samples(graph: &PermutationGraph, root: &[u8], limit: u64) -> Vec<Vec<u8>> {
    let mut samples = vec![root.to_vec()];
    if limit == 1 {
        return samples;
    }

    // A gather g moves the label at g[j] to j. Preserve generator order.
    let mut edges = vec![Vec::new(); root.len()];
    for g in &graph.generators {
        for (dest, &source) in g.iter().enumerate() {
            let source = source as usize;
            if source != dest {
                edges[source].push((dest, g));
            }
        }
    }
    let mut seen = vec![[false; u8::MAX as usize + 1]; root.len()];
    let mut queue = VecDeque::new();
    for (pos, &label) in root.iter().enumerate() {
        seen[pos][usize::from(label)] = true;
        queue.push_back((0usize, pos));
    }
    while let Some((row, source)) = queue.pop_front() {
        let label = usize::from(samples[row][source]);
        for &(dest, g) in &edges[source] {
            if seen[dest][label] {
                continue;
            }
            let id = samples.len();
            let parent = &samples[row];
            let mut child = Vec::with_capacity(root.len());
            for (pos, &from) in g.iter().enumerate() {
                let value = parent[from as usize];
                child.push(value);
                let visited = &mut seen[pos][usize::from(value)];
                if !*visited {
                    *visited = true;
                    queue.push_back((id, pos));
                }
            }
            samples.push(child);
            if samples.len() as u64 == limit {
                return samples;
            }
        }
    }
    samples
}

/// Host staging counts bytes in u32, and both candidate banks share a
/// signed CUB count. Use the compiled stride where the frontier provides it.
fn staging_limit(request: &Request, physical_bytes: Option<u64>) -> Result<u64> {
    let moves = u32::try_from(request.graph.generators.len())
        .map_err(|_| Error::Message("invalid inference move count".into()))?;
    // Match build.shape_contract and the default in BeamStateSizing.cmake.
    let minimum = beam_core::Domain::Permutation {
        logical_bytes: request.graph.center.len() as u64,
        moves,
        alignment: 16,
    }
    .state_bytes()?;
    let stride = physical_bytes.unwrap_or(minimum);
    if stride < minimum || stride % 16 != 0 {
        return Err(Error::Message("invalid inference state stride".into()));
    }
    Ok(request
        .options
        .calibration_max_batch
        .min(beam_core::inference::MAX_PROBE_BATCH / u64::from(moves))
        .min(u64::from(u32::MAX) / stride))
}

/// Fallback for FrontierCalibration callers without the adapter's domain.
/// cuda/static_memory.cu keeps both Stream 3 partition arrays live beside
/// the current frontier. Each parent creates one record per move per array,
/// independent of how many model rows it scores. Total memory gives only a
/// necessary storage bound. The native planner still owns actual admission.
pub(crate) fn frontier_domain(
    request: &Request,
    stride: u64,
    gpu_memory_bytes: &[u64],
) -> Result<Value> {
    let staging = staging_limit(request, Some(stride))?;
    let memory = gpu_memory_bytes
        .iter()
        .min()
        .filter(|_| {
            request.signature["world_size"].as_u64() == Some(gpu_memory_bytes.len() as u64)
        })
        .ok_or_else(|| Error::Message("incomplete inference memory cohort".into()))?;
    let moves = request.graph.generators.len() as u64;
    let packet = 2 * std::mem::size_of::<beam_core::CandidateMeta>() as u64 * moves;
    let per_parent = stride
        .checked_add(packet)
        .ok_or_else(|| Error::Message("inference storage overflow".into()))?;
    let cap = staging.min(*memory / per_parent);
    if cap == 0 {
        return Err(Error::Message("no representable inference batch".into()));
    }
    Ok(json!({
        "source": "frontier_storage", "storage_len": stride,
        "gpu_memory_bytes": gpu_memory_bytes, "legal": cap, "probe_cap": cap
    }))
}

/// A standalone request without a domain has only the caller's limit and ABI
/// bounds. These do not guarantee that the probe fits in host or GPU memory.
pub fn proposal_limit(request: &Request) -> Result<u64> {
    let mut limit = staging_limit(request, None)?;
    if let Some(domain) = request.signature.get("inference_domain") {
        let work = domain["probe_cap"]
            .as_u64()
            .filter(|n| *n > 0)
            .ok_or_else(|| Error::Message("invalid inference probe envelope".into()))?;
        limit = limit.min(work);
    }
    if request.capacity_bootstrap {
        // Explicit readiness-only requests are bounded to one CUDA warp
        // of parent positions. The regular search uses the full domain.
        const WARP_PARENT_POSITIONS: u64 = 32;
        limit = limit.min(WARP_PARENT_POSITIONS);
    }
    if limit == 0 {
        return Err(Error::Message("no representable inference batch".into()));
    }
    Ok(limit)
}

pub fn prepare(request: &Request) -> Result<Prepared> {
    request.options.validate()?;
    let _ = crate::inference::signature_repeats(&request.signature)?;
    let root = match (request.probe_pair, request.probe_start.as_deref()) {
        (Some(_), Some(start)) => {
            request.graph.validate_start(start)?;
            start
        }
        _ => {
            request.graph.validate()?;
            request.graph.center.as_slice()
        }
    };
    if request.beam_width == 0
        || !request.signature.is_object()
        || !request.probe_manifest.is_object()
        || (request.signature.get("inference_key_protocol").is_some()
            && request.ensemble != request.signature.get("inference_readout").is_some())
        || request.artifacts.is_empty()
    {
        return Err(Error::Message("invalid prepared inference request".into()));
    }
    let world = request.signature["world_size"]
        .as_u64()
        .filter(|n| *n > 0 && *n <= 65535)
        .ok_or_else(|| Error::Message("invalid inference world size".into()))?
        as u32;
    let devices: Vec<u32> = serde_json::from_value(request.signature["device_indices"].clone())?;
    let uuids: Vec<String> = serde_json::from_value(request.signature["gpu_uuids"].clone())?;
    if devices.len() != world as usize
        || devices.iter().collect::<BTreeSet<_>>().len() != devices.len()
        || (!uuids.is_empty() && uuids.len() != devices.len())
    {
        return Err(Error::Message("invalid inference device identities".into()));
    }
    let local = request.beam_width.div_ceil(world as u64);
    let maximum = proposal_limit(request)?;
    let capacity = local.min(maximum);
    let cap = capacity;
    // The common comparison workload is a complete largest proposal.
    // Allocating a larger dummy workload distorts short or explicit probes.
    let parents = capacity;
    let mut sample_limit = capacity;
    let mut signature = request.signature.clone();
    let fields = signature.as_object_mut().unwrap();
    fields.remove("paired_batches");
    fields.remove("paired_counts");
    if let Some(pair) = request.probe_pair {
        if request.capacity_bootstrap || !valid_pair(pair, cap, Some(request.beam_width), world) {
            return Err(Error::Message("invalid requested inference comparison".into()));
        }
        // Both dispatches must see every witness. Without an actual start
        // the comparison remains diagnostic (Capture::prepare).
        sample_limit = sample_limit.min(pair[0]).min(pair[1]);
        fields.insert("paired_batches".into(), json!(pair));
        fields.insert(
            "paired_counts".into(),
            json!(counts(pair, request.beam_width, world, parents)),
        );
    }
    let samples = graph_samples(&request.graph, root, sample_limit);
    let sample_sha256 = artifacts::sha256_bytes(&serde_json::to_vec(&samples)?);
    for (key, value) in [
        ("trial_policy", json!(INFERENCE_TRIAL_POLICY)),
        ("schema", json!(10)),
        ("search_policy", json!(POLICY)),
        ("batch_policy", json!(beam_core::inference::INFERENCE_BATCH_POLICY)),
        ("max_batch", json!(maximum)),
        ("capacity_bootstrap_only", json!(request.capacity_bootstrap)),
        ("probe_capacity", json!(capacity)),
        ("probe_parents", json!(parents)),
        ("requested_beam_width", json!(request.beam_width)),
        ("probe", json!(request.helper.sha256)),
        ("probe_protocol", json!(request.protocol)),
        ("artifact_files", json!(request.artifacts)),
        ("probe_manifest", request.probe_manifest.clone()),
        ("sample_policy", json!("position-label-witness-v1")),
        (
            "graph_contract_sha256",
            json!(profile_cache::cache_key(&json!(request.graph))?),
        ),
        ("sample_sha256", json!(sample_sha256)),
    ] {
        fields.insert(key.into(), value);
    }
    let key = profile_cache::cache_key(&signature)?;
    let shared_batch = request
        .shared_profile
        .as_ref()
        .and_then(|v| v["inference"]["parent_batch"].as_u64())
        .filter(|n| request.probe_pair.is_none() && !request.capacity_bootstrap && *n > 0 && *n <= cap);
    Ok(Prepared {
        signature,
        key,
        samples,
        capacity,
        cap,
        parents,
        world,
        devices,
        uuids,
        shared_batch,
    })
}
/// Only the current owner's live, complete sweep can be rebound.
/// A change of K must leave the sampled states and every helper input intact.
fn bind_live_probe(prior: &Value, target: &Value) -> Option<Value> {
    let source = &prior["signature"];
    let mut binding = source.as_object()?.clone();
    binding.insert(
        "requested_beam_width".into(),
        target["requested_beam_width"].clone(),
    );
    if Value::Object(binding) != *target
        || prior["cache_hit"] != false
        || prior["shared_proposal"] != false
        || prior["capacity_limited_search"] != false
        || !prior["rejected"].as_object()?.is_empty()
        || source["capacity_bootstrap_only"] != false
    {
        return None;
    }
    let planned: BTreeSet<u64> = prior["coarse_candidates"]
        .as_array()?
        .iter()
        .chain(prior["refinement_candidates"].as_array()?)
        .map(Value::as_u64)
        .collect::<Option<_>>()?;
    let measured: BTreeSet<u64> =
        serde_json::from_value(prior["measured_candidates"].clone()).ok()?;
    let parents = target["probe_parents"].as_u64()?;
    if planned != measured
        || !measured.contains(&prior["parent_batch"].as_u64()?)
        || prior["records"]
            .as_array()?
            .iter()
            .any(|r| r["parents"].as_u64() != Some(parents))
    {
        return None;
    }
    let mut result = profile_cache::normalize(prior, source, source["max_batch"].as_u64()?).ok()?;
    result["signature"] = target.clone();
    result["probe_reuse"] = json!({
        "source_requested_beam":source["requested_beam_width"],
        "parents_per_rank":parents,"workspace_capacity":target["probe_capacity"],
        "original_wall_seconds":prior["calibration_wall_seconds"],
        "original_process_starts":prior["probe_process_starts"]
    });
    result["calibration_wall_seconds"] = json!(0.);
    result["probe_process_starts"] = json!(0);
    Some(result)
}

pub fn run(request: &Request, cancel: Arc<AtomicBool>) -> Result<Value> {
    run_with_probe(request, cancel, None)
}

pub(crate) fn run_with_probe(
    request: &Request,
    cancel: Arc<AtomicBool>,
    live: Option<&Value>,
) -> Result<Value> {
    run_prepared(request, cancel, live, None)
}

pub(crate) struct Recovery<'a> {
    pub batch: u64,
    pub original_signature: &'a Value,
    pub deadline: Instant,
}

pub(crate) fn run_prepared(
    request: &Request,
    cancel: Arc<AtomicBool>,
    live: Option<&Value>,
    recovery: Option<Recovery<'_>>,
) -> Result<Value> {
    let check_cancel = || {
        if cancel.load(Ordering::Acquire) {
            Err(Error::Message("inference calibration cancelled".into()))
        } else if recovery.as_ref().is_some_and(|r| Instant::now() >= r.deadline) {
            Err(Error::Message(
                "sparse recovery timed out, frontier feasibility undetermined".into(),
            ))
        } else {
            Ok(())
        }
    };
    check_cancel()?;
    let mut prepared = prepare(request)?;
    if let Some(r) = &recovery {
        if r.original_signature != &prepared.signature
            || !(1..=prepared.cap).contains(&r.batch)
            || live.is_some()
            || request.capacity_bootstrap
        {
            return Err(Error::Message("invalid inference recovery binding".into()));
        }
        // Only the actual workspace changes. Preserve P, the input states,
        // artifact identities, rank cohort and requested logical width.
        // A smaller dispatch reads the same manifest's prefix.
        prepared.cap = r.batch;
        prepared.capacity = r.batch;
        prepared.signature = crate::inference_recovery::trial_signature(&prepared.signature, r.batch);
        prepared.shared_batch = None;
    }
    request.helper.verify()?;
    artifacts::verify_all(&request.artifacts)?;
    check_cancel()?;
    let cache = request
        .options
        .cache_dir
        .join("profiles")
        .join(format!("{}.json", prepared.key));
    // A recovery point and a purchased pair both belong to this decision.
    // Only a verified control is reusable. Neither a refused comparison nor
    // a previous trial can satisfy a new explicit purchase.
    let control = recovery.is_none() && request.probe_pair.is_none();
    let free = if !control {
        None
    } else {
        let free = telemetry::free_memory(&prepared.uuids);
        if let Some(hit) = profile_cache::read_inference(
            &cache,
            &prepared.signature,
            request.options.calibration_max_batch,
            free.as_ref(),
        )? {
            check_cancel()?;
            return Ok(hit);
        }
        free
    };
    let directory = request.run_dir.join("calibration");
    fs::create_dir(&directory)?;
    if let Some(data) = live
        .filter(|_| control && prepared.shared_batch.is_none())
        .and_then(|old| bind_live_probe(old, &prepared.signature))
    {
        check_cancel()?;
        // Persist the target binding exactly as for a fresh measurement.
        // A later integer request will still run all-rank native admission.
        profile_cache::write_inference(
            &cache,
            &data,
            &prepared.signature,
            request.options.calibration_max_batch,
        )?;
        artifacts::atomic_json(&directory.join("inference-selection.json"), &data)?;
        return Ok(data);
    }
    let inputs = directory.join("inputs");
    fs::create_dir(&inputs)?;
    let mut manifest = request.probe_manifest.clone();
    // Only the job that owns these inputs may request dispatch measurements.
    // Never inherit an optional comparison from a model or into recovery.
    manifest.as_object_mut().unwrap().remove("eager_dispatch_counts");
    if let Some(pair) = request.probe_pair.filter(|_| recovery.is_none()) {
        let needed = eager_dispatch_counts(pair, request.beam_width, prepared.world, prepared.parents);
        if !needed.is_empty() {
            manifest["eager_dispatch_counts"] = json!(needed);
        }
    }
    manifest["calibration_states"] = json!(prepared.samples);
    manifest["generators"] = json!(request.graph.generators);
    artifacts::atomic_json(
        &inputs.join(if request.ensemble {
            "ensemble.json"
        } else {
            "calibration.json"
        }),
        &manifest,
    )?;
    let started = Instant::now();
    let budget = Duration::try_from_secs_f64(request.options.calibration_seconds)
        .map_err(|_| Error::Message("invalid calibration budget".into()))?;
    let (budget, scope) = if let Some(r) = &recovery {
        check_cancel()?;
        (budget.min(r.deadline.saturating_duration_since(started)), ProbeScope::Recovery)
    } else {
        (budget, ProbeScope::Sweep)
    };
    let mut pool = InferencePool::new(
        PoolConfig {
            command: vec![request.helper.path.to_string_lossy().into_owned()],
            inputs,
            capacity: prepared.capacity,
            parents: prepared.parents,
            world: prepared.world,
            environment: request.environment.clone(),
            cwd: request.run_dir.clone(),
            directory: directory.join("probes"),
            protocol: request.protocol,
        },
        budget,
    )?;
    pool.bind_cancellation(cancel.clone())?;
    let result = pool.tune_scope(
        &TuneConfig {
            cap: prepared.cap,
            parents: prepared.parents,
            world: prepared.world,
            capacity_bootstrap: request.capacity_bootstrap,
            shared_batch: prepared.shared_batch,
            probe_pair: if recovery.is_none() { request.probe_pair } else { None },
            probe_start: request.probe_start.clone(),
            probe_width: Some(request.beam_width),
            device_indices: prepared.devices,
            gpu_uuids: prepared.uuids,
        },
        budget,
        scope,
    );
    check_cancel()?;
    request.helper.verify()?;
    artifacts::verify_all(&request.artifacts)?;
    check_cancel()?;
    let mut data = serde_json::to_value(result?)?;
    data["signature"] = prepared.signature.clone();
    data["initial_free_memory_mib"] = json!(free);
    data["probe_protocol"] = json!(request.protocol);
    data["shared_proposal"] = json!(prepared.shared_batch.is_some());
    data["calibration_wall_seconds"] = json!(started.elapsed().as_secs_f64());
    data["shared_profile"] = if data["shared_profile_validated"] == true {
        json!(request.shared_profile)
    } else {
        Value::Null
    };
    if control {
        profile_cache::write_inference(
            &cache,
            &data,
            &prepared.signature,
            request.options.calibration_max_batch,
        )?;
    } else {
        // Pairs and recovery bypass the cache. Bind their rows to the
        // requested scorer before handing the selected shape to a caller.
        data = profile_cache::normalize(&data, &prepared.signature, prepared.cap)?;
    }
    artifacts::atomic_json(&directory.join("inference-selection.json"), &data)?;
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_sweep_binding_checks_shape_cohort_and_scope() {
        let signature = json!({"probe_capacity":16,"probe_parents":16,"capacity_bootstrap_only":false,
            "world_size":1,"device_indices":[0],"gpu_uuids":["a"],"max_batch":16,
            "requested_beam_width":16});
        let sample = json!([{"index":0,"uuid":"GPU-a","temperature":50,"throttled":false}]);
        let mut prior = json!({"phase":"inference_verified","signature":signature,
            "records":[{"batch":16,"parents":16,"device":0,"seconds":vec![0.1;7],
                "correctness_passed":true,"numeric_error":0,"torch_reserved_peak_bytes":1000}],
            "gpu_telemetry":{"16":{"samples":[sample.clone(),sample],"errors":[],
                "interval_seconds":5.,"throttled":false}},
            "parent_batch":16,"reserve_bytes":(512u64<<20),
            "measured_candidates":[16],"coarse_candidates":[16],"refinement_candidates":[],
            "cache_hit":false,"capacity_limited_search":false,"shared_proposal":false,"rejected":{}});
        let mut target = signature.clone();
        target["requested_beam_width"] = json!(32);
        let bound = bind_live_probe(&prior, &target).unwrap();
        assert_eq!(bound["signature"], target);
        assert_eq!(prior["signature"], signature);
        assert_eq!(bound["probe_process_starts"], 0);
        target["probe_parents"] = json!(32);
        assert!(bind_live_probe(&prior, &target).is_none());
        target["probe_parents"] = json!(16);
        prior["gpu_telemetry"]["16"]["throttled"] = json!(true);
        assert!(bind_live_probe(&prior, &target).is_none());
    }
}
