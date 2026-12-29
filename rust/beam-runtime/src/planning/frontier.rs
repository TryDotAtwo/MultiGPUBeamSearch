//! Single-frontier storage is a result of admission, never a scheduling knob.
use crate::{calibration::Environment, maximum_beam, Error, Result};
use beam_core::planning::{scheduling_key, RING_COUNT, SHARD_COUNT};
use serde_json::Value;

pub(crate) const SINGLE: &str = "BEAM_SINGLE_FRONTIER";

fn negotiated(rows: &[Value]) -> Result<bool> {
    let mut enabled = None;
    for row in rows {
        let value = match row.get("single_frontier_binding").map(Value::as_u64) {
            None | Some(Some(0)) => false,
            Some(Some(1)) => true,
            _ => return Err(Error::Message("invalid single-frontier capability".into())),
        };
        if enabled.replace(value).is_some_and(|prior| prior != value) {
            return Err(Error::Message("mixed single-frontier capabilities".into()));
        }
    }
    Ok(enabled.unwrap_or(false))
}

/// Old workers can report the diagnostic bit without accepting a binding.
pub(crate) fn binding(plans: &[Value]) -> Result<Option<u64>> {
    let enabled = negotiated(plans)?;
    if !enabled && plans.iter().all(|p| p.get("single_frontier").is_none()) {
        return Ok(None);
    }
    let value = plans[0]["single_frontier"]
        .as_u64()
        .filter(|&n| n <= 1)
        .ok_or_else(|| Error::Message("invalid native single_frontier".into()))?;
    if plans.iter().any(|p| p["single_frontier"] != value) {
        return Err(Error::Message("rank plans disagree on single_frontier".into()));
    }
    Ok(enabled.then_some(value))
}

pub(crate) fn bind(env: &mut Environment, plans: &[Value]) -> Result<Option<u64>> {
    let value = binding(plans)?;
    if let Some(n) = value {
        let pin = n.to_string();
        if env.get(SINGLE).is_some_and(|explicit| explicit != &pin) {
            return Err(Error::Message("native plan changed explicit single_frontier".into()));
        }
        env.insert(SINGLE.into(), pin);
    }
    Ok(value)
}

pub(super) struct Policy {
    enabled: bool,
    explicit: Option<String>,
    shared_slot: bool,
    original: Environment,
}

fn geometry(env: &Environment) -> impl Iterator<Item = (String, String)> + '_ {
    env.iter()
        .filter(|(k, _)| scheduling_key(k))
        .map(|(k, v)| (k.clone(), v.clone()))
}

impl Policy {
    pub(super) fn new(ready: &[Value], env: &Environment) -> Result<Self> {
        Ok(Self {
            enabled: negotiated(ready)?,
            explicit: env.get(SINGLE).cloned(),
            shared_slot: ready.iter().all(|r| r["shared_slot_binding"] == 1),
            original: geometry(env).collect(),
        })
    }

    pub(super) fn verify(&self, plans: &[Value], env: &Environment) -> Result<Option<u64>> {
        let value = binding(plans)?;
        if self.enabled != value.is_some()
            || value.is_some_and(|n| {
                self.explicit.iter().chain(env.get(SINGLE)).any(|s| s != &n.to_string())
            })
        {
            return Err(Error::Message("native single-frontier contract changed".into()));
        }
        Ok(value)
    }

    /// The same K can be admitted again in a fresh session with the logical
    /// partition now pinned. Compare the original input rows, not B_MICRO
    /// from the receipt, which counts parents for scalar models.
    fn profile(&self, env: &Environment, plan: &Value) -> Environment {
        let mut profile = self.original.clone();
        profile.extend(geometry(env));
        profile.entry(SHARD_COUNT.into()).or_insert_with(|| plan["SHARD_COUNT"].to_string());
        profile
    }

    pub(super) fn resume(
        &self,
        beam: u64,
        env: &mut Environment,
        startup: Option<&super::StartupMeasurement>,
    ) -> Result<()> {
        let Some(prior) = startup.filter(|m| m.beam == beam) else {
            return Ok(());
        };
        let Some(profile) = &prior.recovery else {
            return Ok(());
        };
        let plan = &prior.layout[0];
        if self.explicit.is_some() || *profile != self.profile(env, plan) {
            return Ok(());
        }
        if self.verify(&prior.layout, env)? != Some(1) {
            return Err(Error::Message("lost recovered single frontier".into()));
        }
        // Replaying only the storage bit can pick a different sort pool
        // after the charge. Preserve the exact geometry that actually loaded.
        env.insert(SINGLE.into(), "1".into());
        for (key, field) in [
            (SHARD_COUNT, "SHARD_COUNT"),
            ("BEAM_STREAM3_RING_SLOTS", "STREAM3_RING_SLOTS"),
            ("BEAM_STREAM4_ACTIVE_SORT_SLOTS", "STREAM4_ACTIVE_SORT_SLOTS"),
            ("BEAM_STREAM4_BATCH_CANDIDATES", "STREAM4_BATCH_CANDIDATES"),
        ] {
            let n = plan[field].as_u64()
                .filter(|&n| n > 0 && prior.layout.iter().all(|p| p[field] == n))
                .ok_or_else(|| Error::Message(format!("invalid recovered {field}")))?;
            env.insert(key.into(), n.to_string());
        }
        if let Some(rings) = super::ring_depth(&prior.layout)? {
            env.insert(RING_COUNT.into(), rings.to_string());
        }
        if self.shared_slot && prior.layout.len() > 1 {
            let slot = plan["STREAM5_SHARED_SLOT"].as_u64()
                .filter(|&n| n <= 1 && prior.layout.iter().all(|p| p["STREAM5_SHARED_SLOT"] == n))
                .ok_or_else(|| Error::Message("invalid recovered Stream5 slot".into()))?;
            env.insert("BEAM_STREAM5_SHARED_SLOT".into(), slot.to_string());
        }
        Ok(())
    }

    pub(super) fn recovered(
        &self,
        rows: &[Value],
        plans: &[Value],
        env: &Environment,
        measure: bool,
    ) -> Result<Option<Environment>> {
        let actual = self.verify(plans, env)?;
        let recovered = rows[0]["single_frontier_recovery"] == true;
        if rows.iter().any(|r| match r.get("single_frontier_recovery") {
            None => recovered,
            Some(value) => value.as_bool() != Some(recovered),
        }) || (recovered && (!measure || actual != Some(1)
            || self.explicit.is_some() || env.contains_key(SINGLE)))
        {
            return Err(Error::Message("invalid single-frontier recovery receipt".into()));
        }
        Ok(recovered.then(|| self.profile(env, &plans[0])))
    }
}

const FIXED: &[&str] = &[
    "GLOBAL_BEAM_WIDTH_EFFECTIVE", "B_MICRO", "SHARD_COUNT", "WORLD_SIZE",
    "LOCAL_RANK", "STREAM1_CONCURRENCY", "STREAM5_SHARED_SLOT", "final_birth_placement",
];

pub(super) fn same_controls(old: &[Value], new: &[Value]) -> bool {
    let pools = [
        "STREAM3_RING_SLOTS", "RING_COUNT", "STREAM4_ACTIVE_SORT_SLOTS",
        "STREAM4_BATCH_CANDIDATES", "single_frontier",
    ];
    old.len() == new.len() && old.iter().zip(new).all(|(a, b)| {
        FIXED.iter().chain(&pools).all(|k| a[*k] == b[*k])
    })
}

/// Only a reported physical 0 -> 1 retry may replace a charged layout.
/// Independent pool dimensions can grow on the freed bytes.
pub(super) fn valid_retry(old: &[Value], new: &[Value]) -> Result<bool> {
    if binding(old)? != Some(0) || binding(new)? != Some(1)
        || !maximum_beam::parallel_against(new, old)?
        || !maximum_beam::parallel_plan(new)?
    {
        return Ok(false);
    }
    Ok(old.iter().zip(new).all(|(a, b)| {
        FIXED.iter().all(|k| a[*k] == b[*k])
            && ["RING_COUNT", "STREAM4_ACTIVE_SORT_SLOTS"].iter().all(|k| {
                a[*k].as_u64().zip(b[*k].as_u64()).is_some_and(|(x, y)| y >= x)
            })
    }))
}

#[test]
fn startup_frontier_binding_is_negotiated_per_cohort_and_preserves_explicit_zero() {
    use serde_json::json;
    let plan = |n: u64| json!({"single_frontier_binding":1,"single_frontier":n});
    let mut env = Environment::new();
    for legacy in [json!({}), json!({"single_frontier":0})] {
        assert_eq!(bind(&mut env, &[legacy]).unwrap(), None);
    }
    assert!(env.is_empty());
    assert_eq!(bind(&mut env, &[plan(0)]).unwrap(), Some(0));
    assert_eq!(env[SINGLE], "0");
    assert!(bind(&mut env, &[plan(1)]).is_err());
    assert!(binding(&[plan(1), plan(0)]).is_err());
    assert!(binding(&[plan(1), json!({})]).is_err());
    assert!(binding(&[plan(2)]).is_err());
    assert!(binding(&[json!({"single_frontier_binding":1})]).is_err());
    env.clear();
    let pair = [plan(1), plan(1)];
    let auto = Policy::new(&pair, &env).unwrap();
    let flag = json!({"single_frontier_recovery":true});
    assert!(auto.recovered(&[flag, json!({})], &pair, &env, true).is_err());
    assert_eq!(bind(&mut env, &pair).unwrap(), Some(1));
    assert_eq!(env, Environment::from([(SINGLE.into(), "1".into())]));
    assert!(!crate::pipeline_cache::same_geometry(&[plan(0)], &[plan(1)]));
}
