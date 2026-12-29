use super::*;
use crate::{
    inference::RankFailure,
    inference_recovery::{resident_parents, select},
    telemetry::parse,
};
use serde_json::json;

struct Probe {
    batch: u64,
    failures: Vec<RankFailure>,
    calls: usize,
    closed: bool,
}

impl InferenceEvaluator for Probe {
    fn capacity(&self) -> u64 {
        self.batch
    }
    fn starts(&self) -> u64 {
        2
    }
    fn close(&mut self) -> Result<()> {
        self.closed = true;
        Ok(())
    }
    fn measure(&mut self, batch: u64, parents: u64, _: Duration) -> Result<ProbeResult> {
        self.calls += 1;
        assert_eq!((batch, parents), (self.batch, 32));
        let sample = parse(
            "0,GPU-a,60,Not Active,Not Active,Not Active\n1,GPU-b,60,Not Active,Not Active,Not Active",
        )?;
        let rows = (0..2)
            .filter(|rank| !self.failures.iter().any(|f| f.rank == *rank))
            .map(|rank| json!({"batch":batch,"device":rank,"parents":parents,
                "sample_protocol":"observed-range-v1","repeats":2,
                "seconds":[0.1,0.11],"correctness_passed":true,"numeric_error":0,
                "torch_reserved_peak_bytes":batch * 100 + u64::from(rank)}))
            .collect();
        Ok(ProbeResult {
            batch: Batch { rows, failures: self.failures.clone() },
            telemetry: Receipt {
                samples: vec![sample.clone(), sample],
                errors: vec![],
                interval_seconds: 5.,
            },
        })
    }
}

fn evidence(batch: u64, failures: Vec<RankFailure>) -> Result<Value> {
    let mut probe = Probe { batch, failures, calls: 0, closed: false };
    let config = TuneConfig {
        cap: batch,
        parents: 32,
        world: 2,
        capacity_bootstrap: false,
        probe_pair: None,
        probe_start: None,
        probe_width: None,
        shared_batch: None,
        device_indices: vec![0, 1],
        gpu_uuids: vec!["a".into(), "b".into()],
    };
    let result = tune_owned(&mut probe, &config, Duration::from_secs(5), ProbeScope::Recovery);
    assert_eq!(probe.calls, 1);
    assert!(probe.closed);
    let mut data = json!(result?);
    data["signature"] = json!({"world_size":2,"probe_parents":32,"max_batch":32,
        "probe_capacity":batch,"device_indices":[0,1],"gpu_uuids":["a","b"],
        "inference_sample_protocol":"observed-range-v1","inference_repeats":2,
        "requested_beam_width":63});
    Ok(data)
}

fn plans(batch: u64) -> Vec<Value> {
    (0..2).map(|rank| json!({
        "GLOBAL_BEAM_WIDTH_EFFECTIVE":63,"BEAM_WIDTH_ALIGNMENT":1,
        "SHARD_COUNT":1,"B_MICRO":batch,"WORLD_SIZE":2,"LOCAL_RANK":rank,
        "STREAM4_BATCH_ALIGNMENT":1,"estimated_required_device_bytes":1,"gpu_budget_bytes":2,
        "STREAM4_ACTIVE_SORT_SLOTS":1,"preferred_sort_slots":1,
        "RING_COUNT":1,"preferred_ring_count":1,"STREAM1_CONCURRENCY":1,
        "STREAM3_RING_SLOTS":1,"resident_staging_slots":1,
        "rank_mark_candidates":100+rank,"cohort_mark_candidates":101
    })).collect()
}

fn capacity(rank: u32) -> RankFailure {
    RankFailure { rank, error: "CUDA out of memory".into(), capacity: true }
}

#[test]
fn recovery_keeps_exact_k_and_p_until_first_parallel_admission() -> Result<()> {
    let mut data = evidence(32, vec![])?;
    let smaller = evidence(16, vec![])?;
    data["records"].as_array_mut().unwrap().extend(smaller["records"].as_array().unwrap().clone());
    data["gpu_telemetry"]["16"] = smaller["gpu_telemetry"]["16"].clone();
    data["rejected"]["8"] = json!("prior capacity rejection");
    let mut probes = vec![];
    let mut checked = vec![];
    let selected = select(&data, 32, 63, None, true, |trial, c| {
        let b = c.parent_batch;
        checked.push(b);
        assert_eq!(trial["signature"]["probe_parents"], 32);
        if b > 2 {
            return Err(Error::CapacityRejected("rank memory".into()));
        }
        assert_eq!(trial["reserve_bytes"], c.reserve_bytes);
        let mut cohort = plans(b);
        if b == 2 {
            cohort[1]["preferred_ring_count"] = json!(2);
        }
        Ok(cohort)
    }, |b| {
        probes.push(b);
        evidence(b, if b == 4 { vec![capacity(1)] } else { vec![] })
    })?;
    assert_eq!(checked, [32, 16, 2, 1]);
    assert_eq!(probes, [4, 2, 1]);
    assert_eq!(selected["parent_batch"], 1);
    assert_eq!(selected["records"][0]["torch_reserved_peak_bytes"], 100);
    assert_eq!(selected["records"][1]["torch_reserved_peak_bytes"], 101);
    assert_eq!(selected["inference_admission"]["plans"], json!(plans(1)));
    assert_eq!(selected["inference_admission"]["unconstrained_batch"], 32);
    assert_eq!(selected["inference_admission"]["attempts"].as_array().unwrap().len(), 5);
    Ok(())
}

#[test]
fn recovery_uses_complete_occupancy_and_skips_rejected_plateaus() -> Result<()> {
    let mut capacity = json!({"plans":plans(32)});
    let resident = resident_parents(&capacity, 2, 2);
    assert_eq!(resident, Some(51));
    capacity["plans"][1]["cohort_mark_candidates"] = json!(100);
    assert_eq!(resident_parents(&capacity, 2, 2), None);
    let mut data = evidence(32, vec![])?;
    // The diagnostic challenger was rejected. A fresh third shape keeps
    // this workload but no longer carries the original pair's key claims.
    data["probe_pair"] = json!([32, 26]);
    data["signature"]["paired_batches"] = json!([32, 26]);
    data["signature"]["paired_counts"] = json!({"32":[1,31,32],"26":[1,5,6,26]});
    data["comparison_status"] = json!("incomplete");
    data["comparison_promoted"] = json!(false);
    data["rejected"]["26"] = json!("prior capacity rejection");
    let mut probes = vec![];
    let selected = select(&data, 32, 63, resident, false, |_, c| {
        if c.parent_batch == 32 {
            return Err(Error::CapacityRejected("capacity".into()));
        }
        Ok(plans(c.parent_batch))
    }, |b| {
        probes.push(b);
        evidence(b, vec![])
    })?;
    assert_eq!(probes, [13]);
    assert_eq!(selected["parent_batch"], 13);
    assert_eq!(selected["inference_admission"]["recovery"]["resident_mark_verified"], true);
    Ok(())
}

#[test]
fn recovery_never_reprobes_success_or_masks_execution_failures() -> Result<()> {
    let data = evidence(32, vec![])?;
    let selected = select(&data, 32, 63, None, true, |_, c| Ok(plans(c.parent_batch)),
        |_| panic!("already admitted"))?;
    assert_eq!(selected["parent_batch"], 32);
    let error = select(&data, 32, 63, None, false,
        |_, _| Err(Error::CapacityRejected("capacity".into())),
        |b| {
            assert_eq!(b, 16);
            evidence(b, vec![capacity(0), RankFailure {
                rank: 1, error: "ABI failure".into(), capacity: false,
            }])
        }).unwrap_err();
    assert!(matches!(error, Error::Message(s) if s.contains("ABI failure")));
    let error = select(&data, 32, 63, None, false,
        |_, _| Err(Error::Message("timed out".into())),
        |_| panic!("timeout must propagate")).unwrap_err();
    assert!(matches!(error, Error::Message(s) if s == "timed out"));
    Ok(())
}
