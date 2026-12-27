//! Native planning protocol fixture, executed as two owned rank processes.
use super::*;
use std::{env, io::BufRead, os::unix::fs::PermissionsExt};

#[test]
#[ignore = "rank subprocess for the startup protocol test"]
fn rank() {
    let mode = env::var("FIXTURE_MODE").unwrap();
    let rank = env::var("RANK").unwrap().parse::<usize>().unwrap();
    let mut ready = json!({"ready":true,"rank":rank});
    if mode != "legacy" && !(mode == "mixed" && rank == 1) {
        ready["startup_protocol"] = json!("cuda-setup-v1");
    }
    println!("\n{ready}");
    let inherited = env::var(HEADROOM).ok();
    let mut measured = false;
    for line in std::io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let k = request["beam"].as_u64().unwrap();
        let setup = request["measure_startup"] == true;
        let charge = request["environment"][HEADROOM].as_str().or(inherited.as_deref());
        assert_eq!(setup, mode != "legacy" && inherited.is_none() && !measured);
        if measured {
            assert_eq!(charge, Some("50"));
        }
        let budget = 100 - charge.unwrap_or("0").parse::<u64>().unwrap();
        // The first K=8 is too large arithmetically. At K=4 one rank
        // cannot prepare. A partial reply must never set the common charge.
        if k * 20 > budget || (setup && k == 4 && rank == 1) {
            println!("{}", json!({"admitted":false,"capacity_rejected":true,"reason":"capacity"}));
            continue;
        }
        let mut plan = json!({
            "GLOBAL_BEAM_WIDTH_EFFECTIVE":k,"BEAM_WIDTH_ALIGNMENT":1,"SHARD_COUNT":1,
            "WORLD_SIZE":2,"LOCAL_RANK":rank,"B_MICRO":1,"STREAM4_BATCH_ALIGNMENT":1,
            "STREAM4_ACTIVE_SORT_SLOTS":1,"RING_COUNT":1,"STREAM3_RING_SLOTS":1,
            "STREAM1_CONCURRENCY":1,"preferred_sort_slots":1,"preferred_ring_count":1,
            "resident_staging_slots":1,"estimated_required_device_bytes":20*k,
            "gpu_budget_bytes":budget
        });
        if setup {
            plan["startup_overhead_bytes"] = if mode == "invalid" {
                json!(-1)
            } else {
                json!(rank * 50)
            };
            measured = k != 4;
        }
        println!("{}", json!({"admitted":true,"plan":plan}));
    }
}

#[test]
fn startup_discovery_retains_the_cohort_charge_only_for_its_profile() {
    let dir = env::temp_dir().join(format!("beam-startup-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let runner = dir.join("rank");
    fs::write(
        &runner,
        "#!/bin/sh\nexec \"$FIXTURE_BIN\" --quiet --ignored --exact --nocapture frontier_native::startup_tests::rank\n",
    )
    .unwrap();
    fs::set_permissions(&runner, fs::Permissions::from_mode(0o700)).unwrap();
    let artifact = json!({"path":runner,"sha256":"0".repeat(64)});
    let mut request: Request = serde_json::from_value(json!({
        "beam_width":"max",
        "inference":{
            "options":{"timeout_seconds":15.0},
            "graph":{"center":[0,1,2,3],"generators":[[1,0,2,3],[0,2,3,1]]},
            "helper":artifact,"artifacts":[],"probe_manifest":{},"ensemble":false,
            "signature":{"world_size":2},"beam_width":2,"protocol":"oneshot",
            "capacity_bootstrap":false,"run_dir":dir,
            "environment":{"FIXTURE_BIN":env::current_exe().unwrap(),"FIXTURE_MODE":"normal"}
        },
        "execution":{
            "runner":artifact,"row_factor":1,"hardware":{"sm_count":1,"l2_bytes":0},
            "physical_bytes":16,"puzzle_id":0,"grow":true,"fixtures":[],"cwd":dir,
            "gpu_memory_bytes":[4096,4096],"frontier_ceiling":15
        }
    }))
    .unwrap();
    let owner = Owner::new(&request, Arc::new(AtomicBool::new(false))).unwrap();
    let inference = json!({"parent_batch":1,"reserve_bytes":91});
    let capacity = owner.discover(&inference, false, "discover").unwrap();
    assert_eq!(capacity["effective_beam"], 2);
    assert_eq!(capacity["plans"][0]["gpu_budget_bytes"], 50);
    let worker = owner.environment(&inference).unwrap();
    assert_eq!(worker[HEADROOM], "50");
    assert_eq!(worker["BEAM_ENSEMBLE_RESERVE_BYTES"], "91");
    for changed in [
        json!({"parent_batch":1,"reserve_bytes":90}),
        json!({"parent_batch":2,"reserve_bytes":91}),
    ] {
        assert!(!owner.environment(&changed).unwrap().contains_key(HEADROOM));
    }
    // A fresh planning process inherits the charge, including at the same K.
    let again = owner.discover(&inference, false, "again").unwrap();
    assert_eq!(again["plans"][1]["gpu_budget_bytes"], 50);
    drop(owner);

    for mode in ["legacy", "explicit", "mixed", "invalid"] {
        request.inference.run_dir = dir.join(mode);
        fs::create_dir(&request.inference.run_dir).unwrap();
        let env = &mut request.inference.environment;
        env.insert("FIXTURE_MODE".into(), mode.into());
        env.remove(HEADROOM);
        if mode == "explicit" {
            env.insert(HEADROOM.into(), "0".into());
        }
        let owner = Owner::new(&request, Arc::new(AtomicBool::new(false))).unwrap();
        let result = owner.discover(&inference, false, "discover");
        if matches!(mode, "legacy" | "explicit") {
            assert_eq!(result.unwrap()["effective_beam"], 5);
            assert_eq!(owner.environment(&inference).unwrap().get(HEADROOM),
                       request.inference.environment.get(HEADROOM));
        } else {
            // An invalid admitted row beside an OOM must remain a protocol error.
            assert!(matches!(result, Err(Error::Message(m)) if m.contains("startup")));
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
