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
    if mode == "recovery" {
        ready["single_frontier_binding"] = json!(1);
        ready["shared_slot_binding"] = json!(1);
    }
    if mode == "layout" || mode == "recovery" {
        ready["ring_depth_tuning"] = json!(1);
        ready["component_protocol"] = json!("persistent-exact-capacity-v1");
    }
    println!("\n{ready}");
    let inherited = env::var(HEADROOM).ok();
    let mut measured = false;
    for line in std::io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let k = request["beam"].as_u64().unwrap();
        let setup = request["measure_startup"] == true;
        let charge = request["environment"][HEADROOM].as_str().or(inherited.as_deref());
        if matches!(mode.as_str(), "layout" | "late_oom" | "late_invalid" | "recovery" | "repriced") {
            let charge = charge.unwrap_or("0").parse::<u64>().unwrap();
            let requested = request["environment"]["BEAM_RING_COUNT"].as_str();
            assert!(requested.is_none() || mode == "layout" || mode == "recovery");
            let rings = requested
                .map(|s| s.parse::<u64>().unwrap())
                .unwrap_or(if charge >= 16 && k >= 10 { 2 } else { 3 });
            if setup && rank == 0 {
                use std::io::Write;
                let mut trace = fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open("setups")
                    .unwrap();
                writeln!(trace, "{k} {charge} {rings}").unwrap();
            }
            // A refused boundary reports no price. The next successful
            // interior upload increases the charge to 16 on rank one.
            if mode == "repriced" && (k * 8 + charge > 128 || (setup && k == 15)) {
                println!("{}", json!({"admitted":false,"capacity_rejected":true,"reason":"oom"}));
                continue;
            }
            // One rank cannot upload the final graph set. The other still
            // has to send a valid observation for this to count as an OOM.
            if setup && rank == 1 && matches!(mode.as_str(), "late_oom" | "late_invalid") && k > 10 {
                println!("{}", json!({"admitted":false,"capacity_rejected":true,"reason":"oom"}));
                continue;
            }
            let mut plan = json!({
                "GLOBAL_BEAM_WIDTH_EFFECTIVE":k,"BEAM_WIDTH_ALIGNMENT":1,"SHARD_COUNT":1,
                "WORLD_SIZE":2,"LOCAL_RANK":rank,"B_MICRO":1,"STREAM4_BATCH_ALIGNMENT":1,
                "STREAM4_ACTIVE_SORT_SLOTS":1,"RING_COUNT":rings,"STREAM3_RING_SLOTS":1,
                "STREAM1_CONCURRENCY":1,"preferred_sort_slots":1,
                "preferred_ring_count":if mode == "late_oom" { 3 } else { 2 },
                "resident_staging_slots":1,"estimated_required_device_bytes":8*k,
                "gpu_budget_bytes":160-charge,"gpu_headroom_bytes":charge
            });
            if mode == "repriced" {
                plan["gpu_budget_bytes"] = json!(128 - charge);
            }
            if mode == "layout" || mode == "recovery" {
                plan["ring_depth_tuning"] = json!(1);
            }
            let recovered = mode == "recovery" && setup && k > 10;
            if mode == "recovery" {
                let env = &request["environment"];
                let pinned = env["BEAM_SINGLE_FRONTIER"].as_str();
                if pinned.is_some() {
                    // Loaded dimensions must survive a higher headroom charge.
                    assert_eq!(pinned, Some("1"));
                    assert_eq!(env["BEAM_STREAM5_SHARED_SLOT"], "0");
                    assert_eq!(env["BEAM_STREAM4_ACTIVE_SORT_SLOTS"], "2");
                    assert_eq!(env["BEAM_STREAM4_BATCH_CANDIDATES"], "4");
                    assert_eq!(env["BEAM_STREAM3_RING_SLOTS"], "1");
                    assert_eq!(env["BEAM_SHARD_COUNT"], "1");
                    assert_eq!(requested, Some("3"));
                    assert_eq!(k, 15);
                    assert!(!setup);
                }
                let single = recovered || pinned.is_some();
                // Available host memory changes when the measured planner is
                // replaced. It must not trigger another GPU allocation.
                plan["history_shared_available_bytes"] = json!(if inherited.is_some() { 99 } else { 100 });
                plan["single_frontier_binding"] = json!(1);
                plan["single_frontier"] = json!(u8::from(single));
                plan["STREAM5_SHARED_SLOT"] = json!(0);
                plan["STREAM4_ACTIVE_SORT_SLOTS"] = json!(if single { 2 } else { 1 });
                plan["STREAM4_BATCH_CANDIDATES"] = json!(4);
            }
            if setup {
                plan["startup_overhead_bytes"] = if k > 11 && mode == "late_invalid" {
                    json!(-1)
                } else {
                    // The final plan is larger. Replanning changes its ring
                    // pool. A cheaper replacement must not erase the charge.
                    let extra = match charge {
                        0 => 8,
                        8 if mode == "late_oom" && k < 10 => 8,
                        8 => 16,
                        _ => 4,
                    };
                    json!(rank * extra)
                };
            }
            let mut row = json!({"admitted":true,"plan":plan});
            if recovered {
                row["single_frontier_recovery"] = json!(true);
            }
            println!("{row}");
            continue;
        }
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
            "gpu_budget_bytes":budget,"gpu_headroom_bytes":100-budget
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
    for mode in ["layout", "late_oom", "late_invalid", "recovery", "repriced"] {
        let root = dir.join(mode);
        fs::create_dir(&root).unwrap();
        request.execution.cwd = root.clone();
        request.inference.run_dir = root.clone();
        let env = &mut request.inference.environment;
        env.insert("FIXTURE_MODE".into(), mode.into());
        env.remove(HEADROOM);
        let owner = Owner::new(&request, Arc::new(AtomicBool::new(false))).unwrap();
        let result = owner.discover(&inference, true, "discover");
        if mode == "late_invalid" {
            assert!(matches!(result, Err(Error::Message(m)) if m.contains("startup")));
            continue;
        }
        let capacity = result.unwrap();
        let env = owner.environment(&inference).unwrap();
        assert_eq!(env[HEADROOM], "16");
        let trace = || fs::read_to_string(root.join("setups")).unwrap();
        let ring = Environment::from([("BEAM_RING_COUNT".into(), "3".into())]);
        if mode == "repriced" {
            assert_eq!(capacity["effective_beam"], 14);
            assert_eq!(capacity["upper_rejected_beam"], 15);
            assert_eq!(trace(), "8 0 3\n15 8 3\n7 8 3\n14 16 2\n");
        } else if mode == "recovery" {
            assert_eq!(capacity["effective_beam"], 15);
            assert_eq!(capacity["plans"][1]["single_frontier"], 1);
            assert_eq!(trace(), "8 0 3\n15 8 3\n");
            let path = owner.directory("fixed").unwrap();
            let mut planner = owner.planner(&env, &path, owner.remaining().unwrap()).unwrap();
            // Reuse the physical recovery even when the fixed-K request now
            // includes the logical partition. Another K still starts unbound.
            let fixed = Environment::from([("BEAM_SHARD_COUNT".into(), "1".into())]);
            let again = planner.admit_selected(15, &fixed).unwrap();
            assert_eq!(again[0]["single_frontier"], 1);
            assert_eq!(planner.admit(13, &fixed).unwrap()[0]["single_frontier"], 0);
            // At K=13 the charge is unchanged. Return the recovered layout,
            // not the arithmetic double-frontier proposal.
            let smaller = planner.admit_selected(13, &fixed).unwrap();
            assert_eq!(smaller[0]["single_frontier"], 1);
            owner.close(&mut planner, &path, &env).unwrap();
            assert_eq!(trace(), "8 0 3\n15 8 3\n13 16 2\n");
        } else if mode == "layout" {
            assert_eq!(capacity["effective_beam"], 15);
            assert_eq!(capacity["plans"][1]["RING_COUNT"], 2);
            assert_eq!(trace(), "8 0 3\n15 8 3\n15 16 2\n");
            let path = owner.directory("fixed").unwrap();
            let mut planner = owner.planner(&env, &path, owner.remaining().unwrap()).unwrap();
            // Same layout and K can use the owner's earlier setup. A new
            // width needs its own observation even with the same ring count.
            for width in [15, 13] {
                let plans = planner.admit_selected(width, &Environment::new()).unwrap();
                assert_eq!(plans[0]["GLOBAL_BEAM_WIDTH_EFFECTIVE"], width);
            }
            owner.close(&mut planner, &path, &env).unwrap();

            // A cache hit in a fresh process needs no upload for the same
            // control, but a different ring depth at the same K needs one.
            use crate::{component_probe::NativeComponents, component_tuning::ComponentEvaluator};
            let mut prior = owner.startup.borrow()[&startup_profile(&env)].clone();
            let mut cached = NativeComponents::launch(
                &[request.execution.runner.path.to_string_lossy().into_owned()],
                &env,
                owner.world,
                13,
                &root,
                &root.join("cache"),
                owner.remaining().unwrap(),
                Arc::new(AtomicBool::new(false)),
            )
            .unwrap();
            for profile in [Environment::new(), ring] {
                let mut plans = cached.admit(&profile).unwrap();
                assert!(cached.confirm_cached(&mut prior, &profile, &mut plans).unwrap());
            }
            cached.close().unwrap();
            assert_eq!(trace(), "8 0 3\n15 8 3\n15 16 2\n13 16 2\n13 16 3\n");
        } else {
            // K=9 was admitted before K=10 raised the charge and lost a
            // ring. The retained lower width must be re-admitted at 16.
            assert_eq!(capacity["effective_beam"], 9);
            assert_eq!(capacity["upper_rejected_beam"], 10);
            assert_eq!(capacity["plans"][1]["gpu_headroom_bytes"], 16);
            assert_eq!(capacity["plans"][1]["gpu_budget_bytes"], 144);
            assert_eq!(capacity["global_optimum_proven"], false);
            assert_eq!(capacity["plans"][1]["RING_COUNT"], 3);
            assert!(trace().contains("9 8 3\n10 8 3\n10 16 2\n9 16 3\n"));
            let path = owner.directory("fixed").unwrap();
            let mut planner = owner.planner(&env, &path, owner.remaining().unwrap()).unwrap();
            assert!(matches!(planner.admit(10, &ring), Err(Error::Contract(_))));
            assert!(matches!(
                planner.admit_selected(15, &Environment::new()),
                Err(Error::CapacityRejected(_))
            ));
            owner.close(&mut planner, &path, &env).unwrap();
            assert!(trace().ends_with("15 16 2\n"));
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
