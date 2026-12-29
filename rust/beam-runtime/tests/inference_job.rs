use beam_core::{config::NativeOptions, search::PermutationGraph};
use beam_runtime::{
    artifacts::Artifact,
    inference::Protocol,
    inference_job::{prepare, Request},
};
use serde_json::json;
use std::{collections::BTreeMap, path::PathBuf};

fn request() -> Request {
    Request {
        options: NativeOptions {
            calibration_max_batch: 32,
            ..NativeOptions::default()
        },
        graph: PermutationGraph {
            center: vec![0, 1, 2],
            generators: vec![vec![1, 0, 2], vec![0, 2, 1]],
        },
        helper: Artifact {
            path: PathBuf::from("/helper"),
            sha256: "a".repeat(64),
            bytes: None,
        },
        artifacts: vec![Artifact {
            path: PathBuf::from("/weights/model"),
            sha256: "b".repeat(64),
            bytes: None,
        }],
        probe_manifest: json!({"weights_dir":"/weights"}),
        ensemble: false,
        signature: json!({"world_size":2,"device_indices":[0,1],"gpu_uuids":["a","b"]}),
        beam_width: 65,
        protocol: Protocol::Oneshot,
        capacity_bootstrap: false,
        probe_pair: None,
        probe_start: None,
        run_dir: PathBuf::from("/run"),
        environment: BTreeMap::new(),
        shared_profile: None,
    }
}

#[test]
fn staging_reserves_final_response_before_alignment() {
    let mut job = request();
    job.options = NativeOptions::default();
    job.beam_width = u64::MAX;
    // Exactly four spare bytes, one missing, no padding, then a new block.
    for (logical, stride) in [(12, 16u64), (13, 32), (16, 32), (17, 32)] {
        job.graph.center = vec![0; logical];
        job.graph.generators = vec![(0..logical as u32).collect()];
        let plan = prepare(&job).unwrap();
        let last = u64::from(u32::MAX) / stride;
        assert_eq!((plan.capacity, plan.parents), (last, last));
        assert!(u32::try_from(plan.parents * stride).is_ok());
        assert!(u32::try_from((plan.parents + 1) * stride).is_err());
    }
    // An older adapter may provide just the observed cap, without shape.
    job.signature["inference_domain"] = json!({"probe_cap":u32::MAX / 64});
    assert_eq!(prepare(&job).unwrap().parents, u64::from(u32::MAX / 64));
}

#[test]
fn request_owns_bounds_cache_identity_and_legal_samples() {
    let request = request();
    let first = prepare(&request).unwrap();
    assert_eq!(
        (first.capacity, first.cap, first.parents, first.world),
        (32, 32, 32, 2)
    );
    assert_eq!(first.samples.len(), 128);
    for state in &first.samples {
        request.graph.validate_start(state).unwrap();
    }
    assert_eq!(first.samples, prepare(&request).unwrap().samples);
    assert_eq!(
        first.signature["search_policy"],
        "rust-calibration-owner-v7"
    );
    assert_eq!(first.signature["batch_policy"], "launch-bisection-v1");
    assert_eq!(first.signature["trial_policy"], "requested-pair-v1");
    let mut changed = request.clone();
    changed.probe_pair = Some([7, 13]);
    changed.probe_start = Some(vec![1, 0, 2]);
    changed.shared_profile = Some(json!({"inference":{"parent_batch":4}}));
    let pair = prepare(&changed).unwrap();
    assert_eq!(pair.shared_batch, None);
    assert_ne!(first.key, pair.key);
    assert_eq!(pair.samples[0], [1, 0, 2]);
    assert_eq!(pair.samples.len(), 7);
    assert_eq!(pair.signature["paired_batches"], json!([7, 13]));
    assert_eq!(pair.signature["paired_counts"]["7"], json!([1, 4, 5, 6, 7]));
    changed.probe_pair = Some([7, 7]);
    assert!(prepare(&changed).is_err());
    changed.probe_pair = Some([7, 33]);
    assert!(prepare(&changed).is_err());
    // Pair probes need a real, representable rank quota. An unbounded
    // preparation request may still use a larger symbolic width below.
    changed.beam_width = (u64::from(u32::MAX) + 1) * 2;
    changed.probe_pair = Some([8, 16]);
    assert!(prepare(&changed).is_err());
    changed = request.clone();
    changed.options.calibration_max_batch = 16;
    assert_ne!(first.key, prepare(&changed).unwrap().key);
    changed = request.clone();
    changed.helper.sha256 = "c".repeat(64);
    assert_ne!(first.key, prepare(&changed).unwrap().key);
    changed = request.clone();
    changed.beam_width = u64::MAX;
    assert_eq!(prepare(&changed).unwrap().parents, 32);
    changed.options = NativeOptions::default();
    changed.signature["inference_domain"] = json!({"probe_cap":131_073});
    let wide = prepare(&changed).unwrap();
    assert_eq!((wide.parents, wide.cap), (131_073, 131_073));
    changed.options.calibration_max_batch = 50_000;
    assert_eq!(prepare(&changed).unwrap().cap, 50_000);
    changed.signature["inference_domain"]["probe_cap"] = json!(0);
    assert!(prepare(&changed).is_err());
    changed = request.clone();
    changed.signature["device_indices"] = json!([0, 0]);
    assert!(prepare(&changed).is_err());
    changed = request.clone();
    changed.artifacts.clear();
    assert!(prepare(&changed).is_err());
    changed = request.clone();
    changed.beam_width = 0;
    assert!(prepare(&changed).is_err());
}
