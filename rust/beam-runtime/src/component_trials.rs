//! Scheduling for the public exact-capacity downstream calibration.
use beam_core::{
    calibration::{Estimate, Measurement},
    inference::{estimate_calibration_compatible, select_calibration_compatible},
};

const BASELINE: &str = "baseline";
const UNSTABLE: &str = "unstable timing samples";

pub enum Admission<T> {
    Admitted { target: T, effective_beam: u64 },
    Rejected(String),
}

pub enum TrialRecord<T> {
    Measured(T),
    Rejected { name: String, reason: String },
}

pub struct Retry<T> {
    pub observation: T,
    pub initial_error: String,
    pub estimate: Estimate,
}

pub struct Selection<T> {
    pub tested: Vec<TrialRecord<T>>,
    pub winner: String,
    pub rejected: Vec<(String, String)>,
    pub retry: Option<Retry<T>>,
}

pub type Admissions<T> = Vec<(String, Admission<T>)>;

pub trait ComponentTrials {
    type Target;
    type Rows;
    type Observation;
    type Error;

    fn has_time(&self) -> Result<bool, Self::Error>;
    fn measure(&self, target: &Self::Target) -> Result<Self::Rows, Self::Error>;
    fn score(
        &self,
        name: &str,
        target: &Self::Target,
        rows: &Self::Rows,
    ) -> Result<(Self::Observation, Vec<f64>), Self::Error>;
    fn admit(&self, rows: &Self::Rows) -> Result<Admissions<Self::Target>, Self::Error>;
    fn value_error(&self, error: &Self::Error) -> Result<Option<String>, Self::Error>;
    fn error(&self, message: String, cause: Option<Self::Error>) -> Self::Error;
}

fn samples(profile: &str, beam: u64, costs: Vec<f64>) -> impl Iterator<Item = Measurement> + '_ {
    costs.into_iter().map(move |cost| Measurement {
        profile: profile.to_owned(),
        parents: beam,
        seconds_by_rank: vec![cost],
        correctness_passed: true,
        memory_admitted: true,
        throttled: false,
    })
}

pub fn run_public_component_trials<P: ComponentTrials>(
    probe: &P,
    beam: u64,
    baseline: &P::Target,
) -> Result<Selection<P::Observation>, P::Error> {
    if !probe.has_time()? {
        return Err(probe.error("no verified component profile".into(), None));
    }

    let rows = probe.measure(baseline)?;
    let (result, costs) = probe.score(BASELINE, baseline, &rows)?;
    let mut measured: Vec<_> = samples(BASELINE, beam, costs).collect();
    let mut tested = vec![TrialRecord::Measured(result)];
    let mut candidates = Vec::new();
    for (name, admission) in probe.admit(&rows)? {
        match admission {
            Admission::Admitted {
                target,
                effective_beam,
            } if effective_beam == beam => {
                candidates.push((name, target));
            }
            Admission::Rejected(reason) => tested.push(TrialRecord::Rejected { name, reason }),
            Admission::Admitted { .. } => {}
        }
    }

    for (name, target) in candidates {
        if !probe.has_time()? {
            break;
        }
        let outcome = probe
            .measure(&target)
            .and_then(|rows| probe.score(&name, &target, &rows));
        match outcome {
            Ok((observation, costs)) => {
                tested.push(TrialRecord::Measured(observation));
                measured.extend(samples(&name, beam, costs));
            }
            Err(error) => {
                let Some(reason) = probe.value_error(&error)? else {
                    return Err(error);
                };
                tested.push(TrialRecord::Rejected { name, reason });
            }
        }
    }

    let mut retry = None;
    if let Err(initial_error) = estimate_calibration_compatible(BASELINE, &measured) {
        if initial_error != UNSTABLE {
            return Err(probe.error(initial_error, None));
        }
        if !probe.has_time()? {
            return Err(probe.error(
                "baseline component calibration unstable; retry skipped because calibration budget expired".into(),
                Some(probe.error(initial_error, None)),
            ));
        }
        let retry_rows = match probe.measure(baseline) {
            Ok(rows) => rows,
            Err(error) => {
                let Some(reason) = probe.value_error(&error)? else {
                    return Err(error);
                };
                return Err(probe.error(
                    format!("baseline component calibration retry failed after initial instability: {reason}"),
                    Some(error),
                ));
            }
        };
        let (observation, costs) = probe.score(BASELINE, baseline, &retry_rows)?;
        let replacement: Vec<_> = samples(BASELINE, beam, costs).collect();
        let estimate = estimate_calibration_compatible(BASELINE, &replacement).map_err(|error| {
            let message = format!("baseline component calibration unstable after 1 retry: {error}");
            probe.error(message, Some(probe.error(error, None)))
        })?;
        measured.retain(|sample| sample.profile != BASELINE);
        measured.extend(replacement);
        retry = Some(Retry {
            observation,
            initial_error,
            estimate,
        });
    }
    let (winner, rejected) = select_calibration_compatible(&measured, BASELINE, 0.05)
        .map_err(|error| probe.error(error, None))?;
    Ok(Selection {
        tested,
        winner: winner.profile,
        rejected,
        retry,
    })
}
