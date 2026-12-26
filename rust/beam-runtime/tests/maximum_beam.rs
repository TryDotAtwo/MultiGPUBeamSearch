use beam_runtime::{
    maximum_beam::{discover, Config},
    Error,
};
use serde_json::json;
use std::time::{Duration, Instant};

#[test]
fn same_integer_scheduler_excludes_lost_concurrency_and_propagates_worker_errors() {
    let config = Config {
        upper_bound: 10000,
        alignment: 256,
        world: 2,
        outer: 16,
        minimum_flush: 0,
    };
    let mut calls = 0;
    let result = discover(
        &config,
        true,
        Instant::now() + Duration::from_secs(10),
        |beam, env| {
            calls += 1;
            assert_eq!(env.len(), 1);
            assert_eq!(env["BEAM_B_MICRO"], "16");
            if beam > 8192 {
                return Err(Error::CapacityRejected("fixture memory bound".into()));
            }
            Ok((0..2)
                .map(|rank| {
                    json!({"GLOBAL_BEAM_WIDTH_EFFECTIVE":beam,"BEAM_WIDTH_ALIGNMENT":256,
                    "SHARD_COUNT":5,"B_MICRO":16,"WORLD_SIZE":2,"STREAM4_BATCH_ALIGNMENT":256,
                    "LOCAL_RANK":rank,"estimated_required_device_bytes":beam,"gpu_budget_bytes":10000,
                    "STREAM4_ACTIVE_SORT_SLOTS":if beam > 6041 { 1 } else { 3 },
                    "RING_COUNT":if beam > 4041 { 2 } else { 4 },
                    "STREAM3_RING_SLOTS":if beam > 3001 { 1 } else { 2 },
                    "STREAM1_CONCURRENCY":1,"resident_staging_slots":2,
                    "preferred_sort_slots":3,"preferred_ring_count":4,"preferred_staging_slots":5})
                })
                .collect())
        },
    )
    .unwrap();
    assert_eq!(result.capacity.effective_beam, 3001);
    assert_eq!(result.capacity.upper_rejected_beam, Some(3002));
    assert!(result.memory_ceiling.is_none());
    assert_eq!(result.capacity.probes, calls);
    assert!(result.capacity.search_complete);
    assert!(!result.capacity.full_step_verified && !result.global_optimum_proven);
    assert!(result.capacity.profile.is_empty());
    let mut attempts = 0;
    assert!(discover(
        &config,
        false,
        Instant::now() + Duration::from_secs(10),
        |_, _| {
            attempts += 1;
            Err(Error::Message("rank failure".into()))
        }
    )
    .is_err());
    assert_eq!(attempts, 1);
}
