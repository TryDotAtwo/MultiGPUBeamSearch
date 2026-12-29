//! Price one complete, fixed-workload inference trial by forward count.
use std::collections::BTreeMap;

#[derive(Default)]
pub(crate) struct ProbeCosts {
    // Equal launch counts can come from different parent batch sizes.
    by_launches: BTreeMap<u64, (u64, f64)>,
}

impl ProbeCosts {
    pub(crate) fn observe(&mut self, launches: u64, seconds: f64) {
        let (count, average) = self.by_launches.entry(launches).or_default();
        *count += 1;
        *average += (seconds - *average) / *count as f64;
    }

    pub(crate) fn predict(&self, launches: u64) -> Option<f64> {
        let mut points: Vec<_> = self
            .by_launches
            .iter()
            .map(|(&n, &(_, t))| (n, t))
            .collect();
        points.sort_unstable_by_key(|&(n, _)| (n.abs_diff(launches), n));
        let &(near, time) = points.first()?;
        let Some(&(other, price)) = points.get(1) else {
            // With a single observation the fixed share is unknown. Price
            // the more expensive of all-fixed and all-per-forward cost.
            return Some(time * (launches.max(near) as f64 / near as f64));
        };
        // Anchor the local line at the nearest group. Both the fixed part
        // and the incremental price of another forward must be nonnegative.
        let slope = ((price - time) / (other as f64 - near as f64))
            .clamp(0., time / near as f64);
        Some(time + slope * (launches as f64 - near as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::ProbeCosts;

    #[test]
    fn prices_use_group_means_nearest_launch_counts_and_physical_slopes() {
        let mut costs = ProbeCosts::default();
        assert_eq!(costs.predict(3), None);
        costs.observe(2, 3.);
        costs.observe(2, 5.);
        assert_eq!(costs.predict(1), Some(4.));
        assert_eq!(costs.predict(6), Some(12.));
        costs.observe(4, 6.);
        assert_eq!(costs.predict(3), Some(5.));
        assert_eq!(costs.predict(8), Some(10.));
        costs.observe(6, 2.);
        // Equal distance prefers the smaller launch count. A negative
        // measured slope cannot credit a future probe with negative work.
        assert_eq!(costs.predict(5), Some(6.));
        assert_eq!(costs.predict(7), Some(2.));
        costs.observe(8, 20.);
        assert_eq!(costs.predict(7), Some(2. + 2. / 6.));
    }
}
