use beam_runtime::{
    inference::{Batch, RankFailure},
    inference_admission::measured_candidates,
    inference_tuning::{tune_inference, InferenceEvaluator, ProbeResult, TuneConfig},
    telemetry::{parse, Receipt},
    Error, Result,
};
use serde_json::json;
use std::time::{Duration, Instant};
struct Engine {
    calls: Vec<u64>,
    timeouts: Vec<Duration>,
    fail_at: Option<(u64, Error)>,
    closed: bool,
    min_rows: Option<u64>,
    max_rows: Option<u64>,
    throttled: bool,
    equal_keys: bool,
    timed_repeats: Option<[usize; 2]>,
    executor: Option<&'static str>,
    differing_rank: Option<(u64, u64)>,
    seconds_per_replay: std::collections::BTreeMap<u64, [f64; 2]>,
    eager: std::collections::BTreeMap<(u64, u64), serde_json::Value>,
}
impl InferenceEvaluator for Engine {
    fn capacity(&self) -> u64 {
        512
    }
    fn starts(&self) -> u64 {
        2
    }
    fn keys_agree(&self, _deadline: Instant) -> Result<bool> {
        Ok(self.equal_keys)
    }
    fn close(&mut self) -> Result<()> {
        self.closed = true;
        Ok(())
    }
    fn measure(&mut self, batch: u64, parents: u64, timeout: Duration) -> Result<ProbeResult> {
        self.calls.push(batch);
        self.timeouts.push(timeout);
        if self.fail_at.as_ref().is_some_and(|(b, _)| *b == batch) {
            return Err(self.fail_at.take().unwrap().1);
        }
        let sample=parse("0,GPU-a,60,Not Active,Not Active,Not Active\n1,GPU-b,60,Not Active,Not Active,Not Active").unwrap();
        let mut telemetry = Receipt {
            samples: vec![sample.clone(), sample],
            errors: vec![],
            interval_seconds: 5.,
        };
        telemetry.samples[1][0].throttled = self.throttled;
        let failures = if self.min_rows.is_some_and(|limit| batch < limit)
            || self.max_rows.is_some_and(|limit| batch > limit)
        {
            vec![RankFailure {
                rank: 1,
                error: "CUDA capacity rejected".into(),
                capacity: true,
            }]
        } else {
            vec![]
        };
        let seconds = if batch == 384 {
            0.5
        } else if batch == 512 {
            0.75
        } else {
            1.
        };
        let mut rows: Vec<_> = if failures.is_empty() {
            (0..2).map(|rank|json!({"batch":batch,"parents":parents,"device":rank,"seconds":vec![seconds;7],"numeric_error":0,"correctness_passed":true,"torch_reserved_peak_bytes":batch*1000})).collect()
        } else {
            vec![]
        };
        if let Some(executor) = self.executor {
            // One unit of launch overhead plus one per captured parent.
            // Alternate the slow rank to test the per-repeat critical path.
            let launches = parents.div_ceil(batch) as f64;
            let wall = (batch + 1) as f64 * launches;
            if self.seconds_per_replay.contains_key(&batch) || !self.eager.is_empty() {
                rows.reverse();
            }
            for row in &mut rows {
                let rank = row["device"].as_u64().unwrap();
                row["executor"] = json!(if self.differing_rank == Some((batch, rank)) {
                    "libtorch_eager"
                } else {
                    executor
                });
                let times: Vec<_> = match self.seconds_per_replay.get(&batch) {
                    Some(cost) => vec![cost[rank as usize] * launches; 7],
                    None => (0u64..7)
                        .map(|i| if i % 2 == rank { wall } else { wall / 2. })
                        .collect(),
                };
                row["seconds"] = json!(times);
                if let Some(dispatches) = self.eager.get(&(batch, rank)) {
                    row["eager_dispatch_seconds"] = dispatches.clone();
                }
            }
        }
        if let Some(lengths) = self.timed_repeats {
            for row in &mut rows {
                let rank = row["device"].as_u64().unwrap() as usize;
                row["sample_protocol"] = json!("observed-range-v1");
                row["repeats"] = json!(lengths[rank]);
                row["seconds"].as_array_mut().unwrap().truncate(lengths[rank]);
            }
        }
        Ok(ProbeResult {
            batch: Batch { rows, failures },
            telemetry,
        })
    }
}
fn engine() -> Engine {
    Engine {
        calls: vec![],
        timeouts: vec![],
        fail_at: None,
        closed: false,
        min_rows: None,
        max_rows: None,
        throttled: false,
        equal_keys: false,
        timed_repeats: None,
        executor: None,
        differing_rank: None,
        seconds_per_replay: Default::default(),
        eager: Default::default(),
    }
}
fn config() -> TuneConfig {
    TuneConfig {
        cap: 512,
        parents: 8192,
        world: 2,
        capacity_bootstrap: false,
        shared_batch: None,
        probe_pair: None,
        probe_width: None,
        probe_start: None,
        device_indices: vec![0, 1],
        gpu_uuids: vec!["a".into(), "b".into()],
    }
}
#[test]
fn a_cold_request_buys_no_optional_work_after_its_first_control() {
    let mut engine = engine();
    let result = tune_inference(&mut engine, &config(), Duration::from_secs(60)).unwrap();
    assert!(engine.closed);
    assert_eq!(result.parent_batch, 512);
    assert_eq!(result.reserve_bytes, 512 << 20);
    assert_eq!(result.estimate.repeats, 7);
    assert_eq!(result.estimate.median, 0.75 / 16384.);
    assert_eq!(result.probe_process_starts, 2);
    assert!(!result.pipeline_verified);
    assert_eq!(engine.calls, [512]);
    assert_eq!(result.coarse_candidates, [512]);
    assert_eq!(result.search_policy, beam_core::inference::INFERENCE_BATCH_POLICY);
    assert_eq!(result.trial_policy, "requested-pair-v1");
    assert!(result.refinement_candidates.is_empty());
    assert!(result.comparison_status.is_none());
}

#[test]
fn only_the_pair_chosen_by_the_caller_can_promote_after_matching_keys() {
    let mut options = config();
    options.probe_pair = Some([512, 384]);
    options.probe_start = Some(vec![1, 0]);
    options.probe_width = Some(16384);
    options.shared_batch = Some(128);
    let budget = Duration::from_secs(60);
    let mut diagnostic = engine();
    let result = tune_inference(&mut diagnostic, &options, budget).unwrap();
    assert_eq!(diagnostic.calls, [512, 384]);
    assert_eq!(result.comparison_status.as_deref(), Some("different_or_missing_keys"));
    assert_eq!(result.parent_batch, 512);
    let mut data = json!(result);
    data["signature"] = json!({"world_size":2,"probe_parents":8192,"probe_capacity":512,
        "max_batch":512,"device_indices":[0,1],"gpu_uuids":["a","b"]});
    let admitted = measured_candidates(&data, 512).unwrap();
    assert_eq!(admitted.len(), 1);
    assert_eq!(admitted[0].parent_batch, 512);

    let mut verified = engine();
    verified.equal_keys = true;
    let result = tune_inference(&mut verified, &options, budget).unwrap();
    assert_eq!(verified.calls, [512, 384]);
    assert_eq!(result.comparison_status.as_deref(), Some("keys_equal"));
    assert_eq!(result.parent_batch, 384);

    options.probe_pair = Some([256, 128]);
    let mut overlap = engine();
    overlap.equal_keys = true;
    let result = tune_inference(&mut overlap, &options, budget).unwrap();
    assert_eq!(overlap.calls, [256, 128]);
    assert_eq!(result.parent_batch, 256);
}

fn graph_request(challenger: u64) -> (Engine, TuneConfig) {
    let mut engine = engine();
    engine.executor = Some("native_cuda_graph");
    engine.equal_keys = true;
    let mut config = config();
    config.cap = 8.max(challenger);
    config.parents = config.cap;
    config.probe_pair = Some([8, challenger]);
    config.probe_start = Some(vec![1, 0]);
    config.probe_width = Some(34);
    (engine, config)
}

#[test]
fn graph_pair_compares_a_largest_rank_forecast_and_retains_raw_receipts() {
    let budget = Duration::from_secs(60);
    // At P=16, 18 -> 17 looks faster. For n=17, 27 -> 34 is slower.
    let (mut helper, config) = graph_request(16);
    let result = tune_inference(&mut helper, &config, budget).unwrap();
    assert_eq!(result.parent_batch, 8);
    assert_eq!(result.estimate.median, 18. / 32.);
    assert_eq!(result.comparison_promoted, Some(false));
    assert_eq!(result.records[2]["seconds"][0], 17.);
    let f = result.comparison_forecast.as_ref().unwrap();
    assert_eq!((f.parents_per_rank, f.largest_rank_parents), (16, 17));
    assert_eq!((f.by_batch[&8].probe_replays, f.by_batch[&8].rank_replays), (2, 3));
    assert_eq!(f.by_batch[&8].low_seconds, 27.);
    assert_eq!(f.by_batch[&16].high_seconds, 34.);
    let mut data = json!(result);
    data["signature"] = json!({"world_size":2,"probe_parents":16,"probe_capacity":16,
        "max_batch":16,"device_indices":[0,1],"gpu_uuids":["a","b"]});
    // A consumer retrying the raw probe favorite cannot bypass the decision.
    data["parent_batch"] = json!(16);
    let admitted = measured_candidates(&data, 16).unwrap();
    assert_eq!(admitted.len(), 1);
    assert_eq!(admitted[0].parent_batch, 8);

    // At P=8, 9 -> 14 looks slower. For n=17, 27 -> 21 is faster.
    let (mut helper, config) = graph_request(6);
    let result = tune_inference(&mut helper, &config, budget).unwrap();
    assert_eq!(result.parent_batch, 6);
    assert_eq!(result.estimate.median, 14. / 16.);
    assert_eq!(result.comparison_promoted, Some(true));
    assert!(!result.stat_rejected.contains_key("6"));
    let f = result.comparison_forecast.unwrap();
    assert_eq!((f.by_batch[&6].probe_replays, f.by_batch[&6].rank_replays), (2, 3));
    assert_eq!(f.by_batch[&8].low_seconds, 27.);
    assert_eq!(f.by_batch[&6].high_seconds, 21.);
}

#[test]
fn imported_pair_cannot_promote_by_losing_the_result_pair_or_reusing_a_forecast() {
    use beam_runtime::inference_admission::capacity_seed;
    let (mut helper, options) = graph_request(6);
    let mut data = json!(tune_inference(&mut helper, &options, Duration::from_secs(60)).unwrap());
    data["signature"] = json!({"world_size":2,"probe_parents":8,"probe_capacity":8,
        "max_batch":8,"device_indices":[0,1],"gpu_uuids":["a","b"],"requested_beam_width":34,
        "trial_policy":"requested-pair-v1",
        "paired_batches":[8,6],"paired_counts":{"8":[1,8],"6":[1,2,5,6]},
        "inference_key_protocol":"scorer-keys-v1","inference_executor":"native_cuda_graph"});
    for row in data["records"].as_array_mut().unwrap() {
        row["key_protocol"] = json!("scorer-keys-v1");
    }
    let admitted = |d: &serde_json::Value| {
        measured_candidates(d, 8).unwrap().into_iter()
            .map(|c| c.parent_batch).collect::<Vec<_>>()
    };
    assert_eq!(capacity_seed(&data, 8).unwrap()["parent_batch"], 6);
    assert_eq!(admitted(&data), [6, 8]);

    for fault in ["pair", "counts", "stale", "keys", "executor", "version"] {
        let mut bad = data.clone();
        match fault {
            "pair" => { bad.as_object_mut().unwrap().remove("probe_pair"); }
            "counts" => bad["signature"]["paired_counts"]["6"] = json!([1, 2, 6]),
            "stale" => bad["records"][2]["seconds"] = json!(vec![40.; 7]),
            "keys" => bad["comparison_status"] = json!("different_or_missing_keys"),
            "executor" => bad["records"][2]["executor"] = json!("libtorch_eager"),
            _ => { bad["records"][2].as_object_mut().unwrap().remove("key_protocol"); }
        }
        assert!(capacity_seed(&bad, 8).is_err(), "{fault}");
        assert_eq!(admitted(&bad), [8], "{fault}");
    }
    let mut stripped = data.clone();
    for key in ["probe_pair", "comparison_promoted", "comparison_status", "comparison_forecast"] {
        stripped.as_object_mut().unwrap().remove(key);
    }
    for key in ["paired_batches", "paired_counts"] {
        stripped["signature"].as_object_mut().unwrap().remove(key);
    }
    assert!(admitted(&stripped).is_empty());

    // A broken control cannot certify a switch even with all challenger ranks.
    data["records"][0]["numeric_error"] = json!(1);
    assert!(admitted(&data).is_empty());
}

#[test]
fn graph_replay_charges_each_rank_before_taking_the_maximum() {
    let (mut helper, mut config) = graph_request(6);
    config.probe_width = Some(33);
    config.device_indices = vec![1, 0];
    config.gpu_uuids = vec!["b".into(), "a".into()];
    helper.seconds_per_replay = [(8, [1., 2.]), (6, [0.9, 1.8])].into();
    let result = tune_inference(&mut helper, &config, Duration::from_secs(60)).unwrap();
    // The slower rank owns 16 parents, not 17. Projecting both at 17
    // predicts 6 -> 5.4 and would incorrectly promote the challenger.
    assert_eq!(result.records[0]["device"], 1);
    assert_eq!(result.measurements[0].seconds_by_rank, [1., 2.]);
    assert_eq!(result.comparison_status.as_deref(), Some("keys_equal"));
    assert_eq!(result.parent_batch, 8);
    assert_eq!(result.comparison_promoted, Some(false));
    let forecast = result.comparison_forecast.as_ref().unwrap();
    assert_eq!(forecast.kind, "native_cuda_graph_rank_replay_forecast");
    assert_eq!(forecast.by_batch[&8].rank_replays, 3);
    assert_eq!(forecast.by_batch[&8].rank_replays_by_rank, [3, 2]);
    assert_eq!(forecast.by_batch[&6].rank_replays_by_rank, [3, 3]);
    assert_eq!(forecast.by_batch[&8].high_seconds, 4.);
    assert_eq!(forecast.by_batch[&6].low_seconds, 5.4);

    // A previously exported promotion must not enter admission as a
    // current forecast. The verified control remains usable.
    let mut legacy = json!(result);
    legacy["signature"] = json!({"world_size":2,"probe_parents":8,"probe_capacity":8,
        "max_batch":8,"device_indices":[1,0],"gpu_uuids":["b","a"],"requested_beam_width":33,
        "paired_batches":[8,6],"paired_counts":{"8":[1,8],"6":[1,2,4,5,6]}});
    legacy["parent_batch"] = json!(6);
    legacy["comparison_promoted"] = json!(true);
    legacy["comparison_forecast"]["kind"] = json!("native_cuda_graph_largest_rank_replay_forecast");
    let admitted = measured_candidates(&legacy, 8).unwrap();
    assert_eq!(admitted.len(), 1);
    assert_eq!(admitted[0].parent_batch, 8);
}

#[test]
fn graph_projection_is_never_a_substitute_for_keys_or_a_common_executor() {
    let budget = Duration::from_secs(60);
    let (mut missing, mut config) = graph_request(6);
    config.probe_width = Some(33);
    missing.equal_keys = false;
    let result = tune_inference(&mut missing, &config, budget).unwrap();
    assert_eq!(result.parent_batch, 8);
    assert_eq!(result.comparison_promoted, Some(false));
    assert_eq!(result.comparison_forecast.unwrap().largest_rank_parents, 17);
    let (mut mixed, config) = graph_request(16);
    mixed.differing_rank = Some((16, 1));
    let result = tune_inference(&mut mixed, &config, budget).unwrap();
    assert_eq!(result.parent_batch, 8);
    assert_eq!(result.comparison_status.as_deref(), Some("executor_mismatch"));
    assert!(result.comparison_forecast.is_none());
    let (mut eager, config) = graph_request(16);
    eager.executor = Some("libtorch_eager");
    let result = tune_inference(&mut eager, &config, budget).unwrap();
    // P=16 does not price the seventeenth eager row on either rank.
    assert_eq!(result.parent_batch, 8);
    assert_eq!(result.comparison_status.as_deref(), Some("missing_eager_timing"));
    assert!(result.comparison_forecast.is_none());
}

#[test]
fn eager_pair_prices_full_and_tail_shapes_before_the_rank_maximum() {
    let budget = Duration::from_secs(60);
    let (mut helper, mut options) = graph_request(6);
    helper.executor = Some("libtorch_eager");
    options.probe_width = Some(33);
    // P=8 costs 9 and 14. At quotas [17,16], B=8 can reuse full groups.
    // B=6 needs a separate full dispatch and tails 5 and 4 respectively.
    // Arrival order is reversed. Charging the wrong tail costs 200.
    helper.eager = [
        ((8, 0), json!({"1":vec![1.;7]})),
        ((8, 1), json!({"1":vec![200.;7]})),
        ((6, 0), json!({"6":vec![4.;7],"5":vec![2.;7],"4":vec![200.;7]})),
        ((6, 1), json!({"6":vec![5.;7],"5":vec![200.;7],"4":vec![3.;7]})),
    ].into();
    let result = tune_inference(&mut helper, &options, budget).unwrap();
    assert_eq!(result.records[0]["device"], 1);
    assert_eq!(result.comparison_status.as_deref(), Some("keys_equal"));
    assert_eq!(result.parent_batch, 6);
    assert_eq!(result.estimate.median, 14. / 16.);
    let f = result.comparison_forecast.as_ref().unwrap();
    assert_eq!(f.kind, "libtorch_eager_rank_dispatch_forecast");
    assert_eq!(f.by_batch[&8].rank_replays_by_rank, [3, 2]);
    assert_eq!((f.by_batch[&8].low_seconds, f.by_batch[&8].high_seconds), (18., 19.));
    assert_eq!(f.by_batch[&6].high_seconds, 13.);

    // A short tail receipt cannot justify a fresh or exported promotion.
    let mut data = json!(result);
    data["signature"] = json!({"world_size":2,"probe_parents":8,"probe_capacity":8,
        "max_batch":8,"device_indices":[0,1],"gpu_uuids":["a","b"],"requested_beam_width":33,
        "paired_batches":[8,6],"paired_counts":{"8":[1,8],"6":[1,2,4,5,6]}});
    assert_eq!(measured_candidates(&data, 8).unwrap()[0].parent_batch, 6);
    let short = json!(vec![3.;6]);
    data["records"][2]["eager_dispatch_seconds"]["4"] = short.clone();
    let admitted = measured_candidates(&data, 8).unwrap();
    assert_eq!(admitted.len(), 1);
    assert_eq!(admitted[0].parent_batch, 8);
    helper.eager.get_mut(&(6, 1)).unwrap()["4"] = short;
    let result = tune_inference(&mut helper, &options, budget).unwrap();
    assert_eq!(result.parent_batch, 8);
    assert_eq!(result.comparison_status.as_deref(), Some("missing_eager_timing"));
}

#[test]
fn declared_samples_cover_all_ranks_shapes_and_oom_fallback() {
    let budget = Duration::from_secs(60);
    let mut control = engine();
    control.timed_repeats = Some([2, 2]);
    control.max_rows = Some(256);
    let winner = tune_inference(&mut control, &config(), budget).unwrap();
    assert_eq!(control.calls, [512, 256]);
    assert_eq!((winner.parent_batch, winner.estimate.repeats), (256, 2));

    let (mut graph, options) = graph_request(6);
    graph.timed_repeats = Some([3, 3]);
    let winner = tune_inference(&mut graph, &options, budget).unwrap();
    assert_eq!((winner.parent_batch, winner.estimate.repeats), (6, 3));
    graph.timed_repeats = Some([2, 3]);
    assert!(tune_inference(&mut graph, &options, budget).is_err());

    let (mut eager, mut options) = graph_request(6);
    eager.executor = Some("libtorch_eager");
    eager.timed_repeats = Some([2, 2]);
    options.probe_width = Some(33);
    for rank in 0..2 {
        eager.eager.insert((8, rank), json!({"1":[1.,1.]}));
        eager.eager.insert((6, rank), json!({"6":[4.,4.],"5":[2.,2.],"4":[3.,3.]}));
    }
    let winner = tune_inference(&mut eager, &options, budget).unwrap();
    assert_eq!((winner.parent_batch, winner.estimate.repeats), (6, 2));
    eager.eager.get_mut(&(6, 1)).unwrap()["4"] = json!([3.]);
    assert!(tune_inference(&mut eager, &options, budget).is_err());
}

#[test]
fn a_direct_pair_respects_rank_size_even_with_a_larger_pool() {
    let (mut helper, mut config) = graph_request(16);
    config.probe_width = Some(30);
    assert!(tune_inference(&mut helper, &config, Duration::from_secs(60)).is_err());
    assert!(helper.calls.is_empty());
}

#[test]
fn explicit_capacity_rejection_uses_smaller_rows_and_throttling_rejects_entire_selection() {
    let mut smaller = engine();
    smaller.max_rows = Some(255);
    let result = tune_inference(&mut smaller, &config(), Duration::from_secs(60)).unwrap();
    assert!(result.capacity_limited_search);
    assert!(result.parent_batch < 256);
    assert_eq!(result.parent_batch, 128);
    assert_eq!(smaller.calls, [512, 256, 128]);
    let mut bad = engine();
    bad.throttled = true;
    assert!(tune_inference(&mut bad, &config(), Duration::from_secs(60)).is_err());
    assert!(bad.closed);
    assert_eq!(bad.calls, [512]);
}
#[test]
fn an_odd_capacity_recovers_all_the_way_to_one_parent() {
    let mut small = engine();
    small.max_rows = Some(1);
    let mut options = config();
    options.cap = 17;
    // Even a short caller budget has room for the complete mock transactions.
    let result = tune_inference(&mut small, &options, Duration::from_secs(5)).unwrap();
    assert_eq!(result.parent_batch, 1);
    assert_eq!(small.calls, [17, 9, 5, 3, 2, 1]);
    assert!(result.capacity_limited_search);
}

#[test]
fn shared_oom_tries_smaller_controls_first_but_keeps_nonmonotone_fallbacks() {
    let mut options = config();
    options.shared_batch = Some(128);
    let mut small = engine();
    small.max_rows = Some(64);
    let budget = Duration::from_secs(60);
    let result = tune_inference(&mut small, &options, budget).unwrap();
    assert_eq!(small.calls, [128, 64]);
    assert_eq!(result.parent_batch, 64);
    assert!(result.capacity_limited_search && !result.shared_profile_validated);
    assert!(!result.stat_rejected.contains_key(&options.cap.to_string()));
    assert!(small.timeouts[1] <= small.timeouts[0]);

    // An off-ladder proposal and every smaller shape fail. Only an
    // intermediate larger shape fits, so neither end is a capacity bound.
    options.cap = 8;
    options.shared_batch = Some(3);
    let mut irregular = engine();
    irregular.min_rows = Some(4);
    irregular.max_rows = Some(4);
    let result = tune_inference(&mut irregular, &options, budget).unwrap();
    assert_eq!(irregular.calls, [3, 2, 1, 8, 4]);
    assert_eq!(result.parent_batch, 4);
    assert!(result
        .measurements
        .iter()
        .all(|m| m.parents == options.parents * u64::from(options.world)));
}

#[test]
fn shared_proposal_and_bootstrap_require_fresh_verified_cohorts() {
    let mut shared = engine();
    let mut options = config();
    options.shared_batch = Some(128);
    let result = tune_inference(&mut shared, &options, Duration::from_secs(60)).unwrap();
    assert!(result.shared_profile_validated);
    assert_eq!(shared.calls, vec![128]);
    let mut bootstrap = engine();
    bootstrap.max_rows = Some(7);
    options.shared_batch = None;
    options.cap = 17;
    options.capacity_bootstrap = true;
    let result = tune_inference(&mut bootstrap, &options, Duration::from_secs(60)).unwrap();
    assert_eq!(result.parent_batch, 5);
    assert_eq!(bootstrap.calls, [17, 9, 5]);
    assert!(bootstrap.timeouts[0] > Duration::from_secs(30));
    assert!(result.refinement_candidates.is_empty());
}

#[test]
fn only_a_deadline_after_a_verified_candidate_can_return_the_incumbent() {
    let budget = Duration::from_secs(60);
    let mut options = config();
    options.probe_pair = Some([512, 256]);
    let mut optional = engine();
    optional.fail_at = Some((256, Error::ProbeTimeout("probe")));
    let result = tune_inference(&mut optional, &options, budget).unwrap();
    assert_eq!(result.comparison_status.as_deref(), Some("incomplete"));
    assert_eq!(result.parent_batch, 512);
    assert_eq!(result.measured_candidates, [512]);
    assert_eq!(result.rejected["256"], "probe timed out");
    assert!(optional.closed);

    let mut first = engine();
    first.fail_at = Some((512, Error::ProbeTimeout("probe")));
    assert!(matches!(
        tune_inference(&mut first, &config(), budget),
        Err(Error::ProbeTimeout(_))
    ));
    assert!(first.closed);

    let mut other = engine();
    other.fail_at = Some((256, Error::Message("probe timed out".into())));
    assert!(matches!(
        tune_inference(&mut other, &options, budget),
        Err(Error::Message(_))
    ));
    assert!(other.closed);
}
