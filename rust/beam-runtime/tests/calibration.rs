use beam_core::calibration::Measurement;
use beam_runtime::calibration::{find_capacity, tune_profiles, Profile, ProfileEvaluator};
use beam_runtime::{Error, Result};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

fn plans(beam: u64) -> Vec<Value> {
    (0..2)
        .map(|rank| {
            json!({"GLOBAL_BEAM_WIDTH_EFFECTIVE":beam,"BEAM_WIDTH_ALIGNMENT":32,
        "WORLD_SIZE":2,"LOCAL_RANK":rank,"B_MICRO":64,"SHARD_COUNT":1,"STREAM4_BATCH_ALIGNMENT":32,
        "estimated_required_device_bytes":512,"gpu_budget_bytes":1024})
        })
        .collect()
}
#[test]
fn capacity_only_retreats_on_explicit_rejection_and_keeps_exact_lower_bound() {
    let deadline = Instant::now() + Duration::from_secs(10);
    let profiles = vec![BTreeMap::new()];
    let result = find_capacity(&profiles, 100, 4, deadline, |beam, _| {
        if beam > 63 {
            Err(Error::CapacityRejected("capacity".into()))
        } else {
            Ok(plans(beam))
        }
    })
    .unwrap();
    assert_eq!(result.requested_beam, 60);
    assert_eq!(result.upper_rejected_beam, Some(64));
    assert!(result.search_complete);
    assert!(!result.full_step_verified);
    assert!(
        find_capacity(&profiles, 100, 4, deadline, |_, _| Err(Error::Message(
            "rank died".into()
        )))
        .unwrap_err()
        .to_string()
        .contains("rank died")
    );
    assert!(find_capacity(&profiles, 100, 4, deadline, |beam, _| Ok(plans(beam + 4))).is_err());
}
struct Engine {
    events: Vec<String>,
}
impl ProfileEvaluator for Engine {
    fn admit(&mut self, environment: &BTreeMap<String, String>) -> Result<Vec<Value>> {
        self.events
            .push(format!("admit:{}", environment["BEAM_B_MICRO"]));
        if self.events.len() > 1 {
            assert_eq!(environment["BEAM_SHARD_COUNT"], "1");
        }
        let mut rows = plans(100);
        for row in &mut rows {
            row["B_MICRO"] = json!(environment["BEAM_B_MICRO"].parse::<u64>().unwrap());
            if environment["BEAM_B_MICRO"] == "96" {
                row["SHARD_COUNT"] = json!(2);
            }
        }
        Ok(rows)
    }
    fn finish_planning(&mut self) -> Result<()> {
        self.events.push("release".into());
        Ok(())
    }
    fn measure(
        &mut self,
        environment: &BTreeMap<String, String>,
        _: &[Value],
    ) -> Result<Vec<Measurement>> {
        assert!(self.events.iter().any(|e| e == "release"));
        assert_eq!(environment["BEAM_SHARD_COUNT"], "1");
        self.events
            .push(format!("measure:{}", environment["BEAM_B_MICRO"]));
        let seconds = if environment["BEAM_B_MICRO"] == "128" {
            9.9 // strictly separated even though the relative gain is only 1%
        } else {
            10.
        };
        Ok(vec![
            Measurement {
                profile: String::new(),
                parents: 100,
                seconds_by_rank: vec![seconds, seconds],
                correctness_passed: true,
                memory_admitted: true,
                throttled: false
            };
            5
        ])
    }
}
#[test]
fn rust_owns_admit_release_measure_select_sequence_and_freezes_microbatch() {
    let environment = |outer: &str| {
        BTreeMap::from([
            ("BEAM_B_MICRO".into(), outer.into()),
            ("BEAM_ENSEMBLE_INFERENCE_MICRO".into(), "32".into()),
        ])
    };
    let profiles = vec![
        Profile {
            name: "baseline".into(),
            environment: environment("64"),
        },
        Profile {
            name: "split".into(),
            environment: environment("48"),
        },
        Profile {
            name: "single-slot".into(),
            environment: environment("50"),
        },
        Profile {
            name: "different-order".into(),
            environment: {
                let mut env = environment("64");
                env.insert("BEAM_SHARD_COUNT".into(), "2".into());
                env
            },
        },
        Profile {
            name: "native-drift".into(),
            environment: environment("96"),
        },
        Profile {
            name: "large".into(),
            environment: environment("128"),
        },
    ];
    let mut engine = Engine { events: vec![] };
    let result = tune_profiles(
        &mut engine,
        &profiles,
        100,
        32,
        Instant::now() + Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(result.estimate.profile, "large");
    assert_eq!(result.environment["BEAM_SHARD_COUNT"], "1");
    for name in ["different-order", "native-drift"] {
        assert!(result.rejected[name].contains("shard count"));
    }
    assert!(result.rejected["split"].contains("partition"));
    assert_eq!(
        engine.events,
        vec![
            "admit:64",
            "admit:48",
            "admit:50",
            "admit:96",
            "admit:128",
            "release",
            "measure:64",
            "measure:50",
            "measure:128"
        ]
    );
    let mut bad = profiles;
    bad[1]
        .environment
        .insert("BEAM_ENSEMBLE_INFERENCE_MICRO".into(), "64".into());
    assert!(tune_profiles(
        &mut engine,
        &bad,
        100,
        32,
        Instant::now() + Duration::from_secs(10)
    )
    .is_err());
}

#[test]
fn full_depth_range_keeps_prefixes_out_of_selection_and_old_receipts() {
    use beam_runtime::{
        calibration::{Environment, FullTrial},
        full_steps::FullSteps,
        working_capacity::require_full_step,
    };

    struct Growth(f64);
    impl ProfileEvaluator for Growth {
        fn full_steps(&self) -> FullSteps {
            FullSteps::for_runner(true, Some("caller-or-copy-slots-v2"))
        }
        fn admit(&mut self, _: &Environment) -> Result<Vec<Value>> {
            Ok(plans(100))
        }
        fn finish_planning(&mut self) -> Result<()> {
            Ok(())
        }
        fn measure(&mut self, _: &Environment, _: &[Value]) -> Result<Vec<Measurement>> {
            unreachable!()
        }
        fn measure_trial(
            &mut self, env: &Environment, _: &[Value], bound: Option<f64>,
        ) -> Result<FullTrial> {
            let sample = |a, b| Measurement {
                profile: String::new(),
                parents: 100,
                seconds_by_rank: vec![a, b],
                correctness_passed: true,
                memory_admitted: true,
                throttled: false,
            };
            if bound.is_none() {
                return Ok(FullTrial::Complete(vec![sample(2., 8.), sample(10., 4.)]));
            }
            assert_eq!(bound, Some(8.));
            if env["BEAM_B_MICRO"] == "128" {
                Ok(FullTrial::RangeExcluded(vec![sample(1., self.0)]))
            } else {
                Ok(FullTrial::Complete(vec![sample(6., 5.), sample(5., 7.)]))
            }
        }
    }

    let profiles = [("baseline", "64"), ("tie", "128"), ("gain", "96")].map(|(name, outer)| Profile {
        name: name.into(),
        environment: Environment::from([
            ("BEAM_B_MICRO".into(), outer.into()),
            ("BEAM_ENSEMBLE_INFERENCE_MICRO".into(), "32".into()),
        ]),
    });
    let tune = |last| {
        tune_profiles(
            &mut Growth(last),
            &profiles,
            100,
            32,
            Instant::now() + Duration::from_secs(10),
        )
    };
    assert!(tune(7.).is_err(), "a prefix faster than the bound proves no loss");
    let result = tune(8.).unwrap();
    assert_eq!(result.estimate.profile, "gain");
    assert_eq!(result.measurements.len(), 4);
    assert_eq!(result.range_excluded["tie"].len(), 1);
    assert_eq!(result.full_step_sample_protocol.as_deref(), Some("observed-range-v1"));
    assert_eq!(result.full_step_repeats, Some(3));
    let mut receipt = json!({
        "phase":"pipeline_measured", "pipeline_verified":true,
        "measurement_scope":"full_requested_frontier", "requested_beam_effective":100,
        "calibration_history":"copy_slots", "selection":"gain", "estimate":result.estimate,
        "measurements": &result.measurements[2..],
    });
    assert!(require_full_step(100, 2, &receipt).is_err());
    receipt["full_step_sample_protocol"] = json!(result.full_step_sample_protocol);
    receipt["full_step_repeats"] = json!(result.full_step_repeats);
    assert_eq!(require_full_step(100, 2, &receipt).unwrap().repeats, 2);
    receipt["full_step_repeats"] = json!(4);
    assert!(require_full_step(100, 2, &receipt).is_err());
    receipt["full_step_repeats"] = json!(3);
    receipt["measurements"][1]["correctness_passed"] = json!(false);
    assert!(require_full_step(100, 2, &receipt).is_err());
    assert!(FullSteps::for_runner(true, None).requested(3).is_err());
    assert!(FullSteps::for_runner(false, Some("caller-or-copy-slots-v2")).requested(3).is_err());
    assert!(Growth(8.).full_steps().requested(17).is_ok());
}
