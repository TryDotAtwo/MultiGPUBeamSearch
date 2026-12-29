use beam_core::calibration::Measurement;
use beam_runtime::{
    inference_admission::{measured_candidates, select_admitted},
    working_capacity, Error,
};
use serde_json::{json, Value};

fn calibration() -> Value {
    let mut rows = vec![];
    let mut telemetry = serde_json::Map::new();
    for (batch, seconds) in [(8, 0.2), (16, 0.1), (32, 0.09)] {
        for rank in 0..2 {
            rows.push(json!({"batch":batch,"parents":129,"device":rank,"seconds":vec![seconds;7],
                "correctness_passed":true,"numeric_error":0,"torch_reserved_peak_bytes":batch*(128u64<<20)}));
        }
        let sample = json!([{"index":0,"uuid":"GPU-a","temperature":50,"throttled":false},
            {"index":1,"uuid":"GPU-b","temperature":51,"throttled":false}]);
        telemetry.insert(
            batch.to_string(),
            json!({"samples":[sample.clone(),sample],
            "errors":[],"interval_seconds":5.,"throttled":false}),
        );
    }
    json!({"signature":{"world_size":2,"device_indices":[0,1],"gpu_uuids":["a","b"],"max_batch":32,
        "requested_beam_width":4097},"phase":"inference_verified","parent_batch":16,
        "reserve_bytes":(16u64*128<<20),"records":rows,"gpu_telemetry":telemetry})
}

#[test]
fn fixture_state_budget_does_not_silently_cap_symbolic_maximum() {
    let center: Vec<u8> = (0..96).collect();
    let generator: Vec<u32> = (0..96).rev().collect();
    let artifact = json!({"path":"/fixture","sha256":"0".repeat(64),"bytes":null});
    let mut request: beam_runtime::frontier_job::Request = serde_json::from_value(json!({
        "beam_width":"max",
        "inference":{"options":{"calibration_frontier_max_states":8192},
            "graph":{"center":center,"generators":[generator]},"helper":artifact,
            "artifacts":[],"probe_manifest":{},"ensemble":false,
            "signature":{"world_size":1,"device_indices":[0],"gpu_uuids":["a"]},
            "beam_width":4096,"protocol":"oneshot","capacity_bootstrap":false,
            "run_dir":"/tmp/job","environment":{},"shared_profile":null},
        "execution":{"runner":artifact,"row_factor":1,"hardware":{"sm_count":1,"l2_bytes":0},
            "physical_bytes":112,"puzzle_id":0,"grow":true,"fixtures":[],"cwd":"/tmp",
            "gpu_memory_bytes":[1073741824]}
    }))
    .unwrap();
    request.inference.options.calibration_max_batch = 65_536;
    request.inference.signature["world_size"] = json!(128);
    request.execution.gpu_memory_bytes = vec![1 << 30; 128];
    assert_eq!(request.initial_inference_width().unwrap(), 128 * 65_536);
    request.inference.signature["world_size"] = json!(1);
    request.execution.gpu_memory_bytes.truncate(1);
    assert!(request.capacity_ceiling().unwrap().upper_bound > 8192);
    request.execution.frontier_ceiling = Some(8192);
    assert_eq!(request.initial_inference_width().unwrap(), 8192);
    assert_eq!(request.capacity_ceiling().unwrap().upper_bound, 8192);
}
fn plans(beam: u64) -> Vec<Value> {
    (0..2)
        .map(|rank| {
            json!({"GLOBAL_BEAM_WIDTH_EFFECTIVE":beam,"BEAM_WIDTH_ALIGNMENT":1024,
        "SHARD_COUNT":1,"B_MICRO":8,"WORLD_SIZE":2,"STREAM4_BATCH_ALIGNMENT":1024,
        "LOCAL_RANK":rank,"estimated_required_device_bytes":100,"gpu_budget_bytes":1000})
        })
        .collect()
}

#[test]
fn admission_changes_only_measured_batch_never_requested_width() {
    let data = calibration();
    let candidates = measured_candidates(&data, 32).unwrap();
    assert_eq!(
        candidates
            .iter()
            .map(|c| c.parent_batch)
            .collect::<Vec<_>>(),
        [16, 32, 8]
    );
    let mut calls = vec![];
    let (selected, rank_plans) = select_admitted(&data, 32, 4097, |candidate| {
        calls.push(candidate.parent_batch);
        if candidate.parent_batch >= 16 {
            Err(Error::CapacityRejected(
                "measured reserve does not fit".into(),
            ))
        } else {
            Ok(plans(4097))
        }
    })
    .unwrap();
    assert_eq!(calls, [16, 32, 8]);
    assert_eq!(selected["parent_batch"], 8);
    assert_eq!(selected["inference_admission"]["requested_beam"], 4097);
    assert_eq!(rank_plans[0]["GLOBAL_BEAM_WIDTH_EFFECTIVE"], 4097);
    let mut fatal_calls = 0;
    assert!(select_admitted(&data, 32, 4097, |_| {
        fatal_calls += 1;
        Err(Error::Message("rank died".into()))
    })
    .is_err());
    assert_eq!(fatal_calls, 1);
    assert!(select_admitted(&data, 32, 4097, |_| Ok(plans(4096))).is_err());
    assert!(
        select_admitted(&data, 32, 4097, |_| {
            let mut incomplete = plans(4097);
            incomplete.truncate(1);
            incomplete[0]["WORLD_SIZE"] = json!(1);
            Ok(incomplete)
        })
        .is_err(),
        "one valid rank cannot replace the requested two-rank cohort"
    );
    assert!(
        select_admitted(&data, 32, 4097, |_| {
            let mut unordered = plans(4097);
            unordered.swap(0, 1);
            Ok(unordered)
        })
        .is_err(),
        "the communicator rank order must match the requested cohort"
    );
}

#[test]
fn unsafe_or_incomplete_inference_cohorts_are_not_capacity_candidates() {
    let mut data = calibration();
    data["records"][4]["numeric_error"] = json!(1);
    data["gpu_telemetry"]["8"]["samples"][1][0]["throttled"] = json!(true);
    let candidates = measured_candidates(&data, 32).unwrap();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].parent_batch, 16);
    data["records"][3]["device"] = json!(0);
    assert!(measured_candidates(&data, 32).unwrap().is_empty());
}

#[test]
fn maximum_preserves_the_calibrated_control_across_overlapping_medians() {
    use beam_core::calibration::select_separated;
    use beam_runtime::{frontier_job::refine_maximum, inference_admission::capacity_seed};

    let mut data = calibration();
    data["records"][5]["seconds"][6] = json!(0.11);
    let mut measurements = vec![];
    for rows in data["records"].as_array().unwrap().chunks_exact(2) {
        for i in 0..7 {
            measurements.push(Measurement {
                profile: rows[0]["batch"].to_string(),
                parents: 2 * rows[0]["parents"].as_u64().unwrap(),
                seconds_by_rank: rows
                    .iter()
                    .map(|r| r["seconds"][i].as_f64().unwrap())
                    .collect(),
                correctness_passed: true,
                memory_admitted: true,
                throttled: false,
            });
        }
    }
    let (winner, rejected) = select_separated(&measurements, "16").unwrap();
    assert_eq!(winner.profile, "16");
    assert!(rejected.contains_key("32"));
    data["stat_rejected"] = json!(rejected);
    let seed = capacity_seed(&data, 32).unwrap();
    assert_eq!(seed["parent_batch"], data["parent_batch"]);
    assert_eq!(seed["reserve_bytes"], data["reserve_bytes"]);
    assert_eq!(seed["records"], data["records"]);

    let (capacity, bound) = refine_maximum(
        json!({"effective_beam":4096}),
        seed,
        32,
        |width, _| {
            let mut exact = data.clone();
            exact["signature"]["requested_beam_width"] = json!(width);
            Ok(exact)
        },
        |_, _| panic!("unchanged control must not trigger a second discovery"),
    )
    .unwrap();
    assert_eq!(bound["signature"]["requested_beam_width"], 4096);
    assert_eq!(bound["parent_batch"], 16);
    assert_eq!(capacity["inference_refinement"][0]["readmitted"], false);

    data["gpu_telemetry"]["16"] = Value::Null;
    assert!(capacity_seed(&data, 32).is_err());
}

#[test]
fn startup_contract_refines_only_when_the_rank_kernel_choice_changes() {
    let mut initial = calibration();
    let reference = json!({"packed":false,"packed_ms":2.0,"reference_ms":1.0});
    initial["records"][2]["folded_input"] = reference.clone();
    initial["records"][3]["folded_input"] = reference;
    let (capacity, _) = beam_runtime::frontier_job::refine_maximum(
        json!({"effective_beam":4097}),
        initial.clone(),
        32,
        |width, round| {
            let mut measured = initial.clone();
            measured["signature"]["requested_beam_width"] = json!(width);
            // Same batch and reserve. Only rank 1 switches its kernel.
            measured["records"][3]["folded_input"] = json!({
                "packed":true,"packed_ms":if round == 0 {0.5} else {0.4},"reference_ms":1.0
            });
            Ok(measured)
        },
        |_, round| {
            assert_eq!(round, 0, "timing noise must not repeat discovery");
            Ok(json!({"effective_beam":4096}))
        },
    )
    .unwrap();
    assert_eq!(capacity["effective_beam"], 4096);
    assert_eq!(capacity["inference_refinement"][0]["readmitted"], true);
    assert_eq!(capacity["inference_refinement"][1]["readmitted"], false);
}

#[test]
fn maximum_rebinds_exact_width_after_inference_reserve_changes() {
    use beam_runtime::frontier_job::refine_maximum;
    use std::cell::Cell;
    let calls = Cell::new(0);
    let admissions = Cell::new(0);
    let previous = calibration();
    let (capacity, inference) = refine_maximum(
        json!({"effective_beam":4097}),
        previous.clone(),
        32,
        |beam, _| {
            calls.set(calls.get() + 1);
            let mut value = previous.clone();
            value["signature"]["requested_beam_width"] = json!(beam);
            value["parent_batch"] = json!(8);
            value["reserve_bytes"] = json!(8u64*128 << 20);
            Ok(value)
        },
        |chosen, _| {
            admissions.set(admissions.get() + 1);
            assert_eq!(chosen["parent_batch"], 8);
            Ok(json!({"effective_beam":4096}))
        },
    )
    .unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(admissions.get(), 1);
    assert_eq!(capacity["effective_beam"], 4096);
    assert_eq!(inference["signature"]["requested_beam_width"], 4096);
    assert_eq!(capacity["inference_refinement"][0]["readmitted"], true);
    assert_eq!(capacity["inference_refinement"][1]["readmitted"], false);
    assert!(refine_maximum(
        json!({"effective_beam":4097}),
        previous.clone(),
        32,
        |_, _| {
            let mut invalid = previous.clone();
            invalid["rejected"] = json!({"16":"GPU telemetry missing"});
            Ok(invalid)
        },
        |_, _| unreachable!()
    )
    .is_err());
    assert!(refine_maximum(
        json!({"effective_beam":4096}),
        previous.clone(),
        32,
        |_, _| Ok(previous.clone()),
        |_, _| unreachable!()
    )
    .is_err());
}

fn full(beam: u64, seconds: f64) -> Value {
    let rows: Vec<_> = (0..5)
        .map(|_| Measurement {
            profile: "baseline".into(),
            parents: beam,
            seconds_by_rank: vec![seconds * beam as f64; 2],
            correctness_passed: true,
            memory_admitted: true,
            throttled: false,
        })
        .collect();
    json!({"phase":"pipeline_measured","pipeline_verified":true,"measurement_scope":"full_requested_frontier",
        "requested_beam_effective":beam,"selection":"baseline","cache_hit":false,"environment":{"BEAM_ENSEMBLE_INFERENCE_MICRO":"8"},
        "estimate":beam_core::calibration::estimate("baseline", &rows).unwrap(),"measurements":rows})
}
#[test]
fn working_width_requires_measured_same_profile_and_saturated_reference() {
    let mut widths = vec![];
    let result = working_capacity::choose(4096, full(4096, 2.), 8, 2, |width, _| {
        widths.push(width);
        Ok(full(width, 1.))
    })
    .unwrap();
    assert_eq!(widths, [2048, 1024]);
    assert_eq!(result.beam, 2048);
    assert!(result.efficiency_verified);
    assert_eq!(result.comparisons.len(), 2);
    assert!(working_capacity::choose(16, full(16, 1.), 8, 2, |_, _| unreachable!()).is_err());
    assert!(
        working_capacity::choose(4096, full(4096, 1.), 8, 2, |width, _| {
            let mut row = full(width, 1.);
            row["environment"]["BEAM_ENSEMBLE_INFERENCE_MICRO"] = json!("16");
            Ok(row)
        })
        .is_err()
    );
    let mut forged = full(4096, 1.);
    forged["estimate"]["median"] = json!(0.00001);
    assert!(working_capacity::require_full_step(4096, 2, &forged).is_err());
}

#[test]
fn the_working_floor_includes_equality_and_requires_a_fresh_reference() {
    let selected =
        working_capacity::choose(64, full(64, 0.0125), 8, 2, |width, _| Ok(full(width, 0.01)))
            .unwrap();
    assert_eq!(selected.beam, 64);
    let row = &selected.comparisons[0];
    assert_eq!(row["reference_beam"], 32);
    assert_eq!(row["full_step_time_ratio"], 2.5);
    assert_eq!(row["quality_measured"], false);
    assert_eq!(row["decision_sensitive_to_timing"], false);
    assert!(working_capacity::choose(64, full(64, 0.0125), 8, 2, |width, _| {
        let mut reference = full(width, 0.01);
        reference["cache_hit"] = json!(true);
        Ok(reference)
    })
    .is_err());
}
