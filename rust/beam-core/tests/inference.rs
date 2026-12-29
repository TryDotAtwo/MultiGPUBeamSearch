use beam_core::{
    calibration::Measurement,
    inference::{coarse_batches, refinement_batches, select_inference},
};
use std::collections::BTreeSet;

#[test]
fn bounded_inference_candidates_preserve_non_power_of_two_cap() {
    let coarse = coarse_batches(1000).unwrap();
    assert_eq!(coarse, [1000, 500, 250, 125, 63, 32, 16, 8, 4, 2, 1]);
    assert_eq!(coarse_batches(17).unwrap(), [17, 9, 5, 3, 2, 1]);
    assert_eq!(coarse_batches(1).unwrap(), [1]);
    assert!(coarse_batches(0).is_err());
    let cap = beam_core::inference::MAX_PROBE_BATCH;
    let largest = coarse_batches(cap).unwrap();
    assert_eq!(largest[0], cap);
    assert_eq!(largest.last(), Some(&1));
    assert!(largest.windows(2).all(|p| p[1] == p[0].div_ceil(2)));
    assert!(coarse_batches(cap + 1).is_err());
}

#[test]
fn refinement_bisects_the_two_open_gaps_larger_first() {
    let visited = BTreeSet::from([0, 2, 6, 11, 18, 20, 100]);
    assert_eq!(refinement_batches(11, 23, &visited).unwrap(), [14, 8]);
    assert_eq!(refinement_batches(11, 15, &visited).unwrap(), [13, 8]);
    let none = BTreeSet::new();
    assert_eq!(refinement_batches(1, 3, &none).unwrap(), [2]);
    assert_eq!(refinement_batches(3, 3, &none).unwrap(), [1]);
    assert!(refinement_batches(1, 1, &none).unwrap().is_empty());
    assert!(refinement_batches(4, 9, &BTreeSet::from([3, 5])).unwrap().is_empty());
    assert!(refinement_batches(0, 9, &none).is_err());
    assert!(refinement_batches(10, 9, &none).is_err());
}

#[test]
fn noisy_baseline_does_not_disqualify_complete_stable_inference_cohort() {
    let row = |profile: &str, seconds: f64| Measurement {
        profile: profile.into(),
        parents: 1024,
        seconds_by_rank: vec![seconds / 2., seconds],
        correctness_passed: true,
        memory_admitted: true,
        throttled: false,
    };
    let mut samples = vec![
        row("256", 1.),
        row("256", 4.),
        row("256", 2.),
        row("256", 7.),
        row("256", 3.),
    ];
    samples.extend(vec![row("512", 0.5); 7]);
    let (winner, rejected) = select_inference(&samples, "256").unwrap();
    assert_eq!(winner.profile, "512");
    assert!(!rejected.contains_key("256"));
    let (unchanged, _) = select_inference(&samples[..5], "256").unwrap();
    assert_eq!((unchanged.low, unchanged.high), (1. / 1024., 7. / 1024.));
    for sample in &mut samples {
        sample.throttled = true;
    }
    assert!(select_inference(&samples, "256").is_err());
}

#[test]
fn separated_sub_two_percent_gain_is_eligible_on_both_interfaces() {
    let mut rows = Vec::new();
    for (profile, seconds) in [("default", 1.0), ("challenger", 0.99)] {
        rows.extend(vec![
            Measurement {
                profile: profile.into(),
                parents: 128,
                seconds_by_rank: vec![seconds],
                correctness_passed: true,
                memory_admitted: true,
                throttled: false,
            };
            5
        ]);
    }
    let (a, _) = select_inference(&rows, "default").unwrap();
    let (b, _) = beam_core::inference::select_inference_compatible(&rows, "default").unwrap();
    assert_eq!(a.profile, "challenger");
    assert_eq!(a.profile, b.profile);
}
