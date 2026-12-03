//! Select, advance and stop the measured full-frontier refinement.
use beam_core::{
    calibration::{Estimate, Measurement},
    inference::select_calibration_compatible,
};

#[derive(Clone, Copy)]
pub enum Stop {
    TimeBudget,
    CoarseMeasurementFailed,
    NoGain,
    NoValidNeighborMeasurements,
    NoNewAdmissibleNeighbors,
    RoundLimit,
}

impl Stop {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TimeBudget => "time_budget",
            Self::CoarseMeasurementFailed => "coarse_measurement_failed",
            Self::NoGain => "no_statistically_separated_gain",
            Self::NoValidNeighborMeasurements => "no_valid_neighbor_measurements",
            Self::NoNewAdmissibleNeighbors => "no_new_admissible_neighbors",
            Self::RoundLimit => "round_limit",
        }
    }
}

pub struct Round {
    pub samples: Vec<Measurement>,
    pub proposed: usize,
    pub admitted: usize,
    pub measured: usize,
    pub out_of_time: bool,
}

pub struct Selection {
    pub winner: Estimate,
    pub rejected: Vec<(String, String)>,
    pub round_winners: Vec<String>,
    pub stop: Stop,
}

pub fn refine<E>(
    mut samples: Vec<Measurement>,
    prior_stop: Option<Stop>,
    max_rounds: usize,
    mut round: impl FnMut(usize, &str) -> Result<Round, E>,
    error: impl Fn(String) -> E,
) -> Result<Selection, E> {
    let select = |samples: &[Measurement], baseline: &str| {
        select_calibration_compatible(samples, baseline, 0.02).map_err(&error)
    };
    let (mut winner, mut rejected) = select(&samples, "baseline")?;
    let mut stop = prior_stop.or_else(|| (winner.profile == "baseline").then_some(Stop::NoGain));
    let mut round_winners = Vec::new();
    for index in 0..max_rounds {
        if stop.is_some() {
            break;
        }
        let previous = winner.profile.clone();
        let action = round(index, &previous)?;
        samples.extend(action.samples);
        (winner, rejected) = select(&samples, "baseline")?;
        round_winners.push(winner.profile.clone());
        stop = if action.out_of_time {
            Some(Stop::TimeBudget)
        } else if action.admitted > 0 && action.measured == 0 {
            Some(Stop::NoValidNeighborMeasurements)
        } else if action.proposed == 0 || action.admitted == 0 {
            Some(Stop::NoNewAdmissibleNeighbors)
        } else if select(&samples, &previous)?.0.profile == previous {
            Some(Stop::NoGain)
        } else {
            None
        };
    }
    Ok(Selection {
        winner,
        rejected,
        round_winners,
        stop: stop.unwrap_or(Stop::RoundLimit),
    })
}
