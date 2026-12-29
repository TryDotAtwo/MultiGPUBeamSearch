use beam_runtime::artifacts::{sha256_file, Artifact};
use beam_runtime::profile_cache::{cache_key, read_inference, write_inference};
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs};

fn fixture() -> (Value, Value, BTreeMap<String, u64>) {
    let signature = json!({"schema":10,"search_policy":"rust-inference-v1",
        "world_size":2,"device_indices":[0,1],"gpu_uuids":["a","b"],"max_batch":32});
    let row = |rank| {
        json!({"batch":16,"parents":129,"device":rank,"seconds":vec![0.1;7],
        "correctness_passed":true,"numeric_error":0,"torch_reserved_peak_bytes":1000})
    };
    let sample = json!([{"index":0,"uuid":"GPU-a","temperature":50,"throttled":false},
        {"index":1,"uuid":"GPU-b","temperature":51,"throttled":false}]);
    let data = json!({"signature":signature,"phase":"inference_verified","parent_batch":16,
        "reserve_bytes":(512u64<<20),"records":[row(0),row(1)],
        "gpu_telemetry":{"16":{"samples":[sample.clone(),sample],"errors":[],
            "interval_seconds":5.,"throttled":false}},
        "capacity_limited_search":true,"initial_free_memory_mib":{"a":8000,"b":8001},
        "estimate":{"median":9999.},"cache_hit":false});
    (
        signature,
        data,
        BTreeMap::from([("a".into(), 8000), ("b".into(), 8001)]),
    )
}

#[test]
fn reserve_combines_each_workers_own_peak_and_residual() {
    let (_, mut data, _) = fixture();
    data["records"][0]["torch_reserved_peak_bytes"] = json!(1u64 << 30);
    data["records"][0]["outside_allocator_bytes"] = json!(1u64 << 30);
    data["records"][1]["torch_reserved_peak_bytes"] = json!(1536u64 << 20);
    data["reserve_bytes"] = json!(2u64 << 30);
    let measured = || beam_runtime::inference_admission::measured_candidates(&data, 32).unwrap();
    assert_eq!(measured()[0].reserve_bytes, 2u64 << 30);
    data["records"][1]["outside_allocator_bytes"] = json!(u64::MAX);
    assert!(beam_runtime::inference_admission::measured_candidates(&data, 32).unwrap().is_empty());
}

#[test]
fn paired_cache_binds_the_ensemble_readout_and_reprices_a_direct_measurement() {
    let (mut signature, mut data, free) = fixture();
    signature["inference_key_protocol"] = json!("scorer-keys-v1");
    signature["inference_sample_protocol"] = json!("observed-range-v1");
    signature["inference_repeats"] = json!(2);
    signature["inference_executor"] = json!("libtorch_eager");
    signature["inference_readout"] = json!("cutlass");
    signature["inference_backend"] = json!("cutlass");
    signature["probe_capacity"] = json!(32);
    signature["requested_beam_width"] = json!(258);
    signature["paired_batches"] = json!([16, 32]);
    signature["paired_counts"] = json!({"16":[1,16],"32":[1,32]});
    data["signature"] = signature.clone();
    data["parent_batch"] = json!(32);
    data["probe_pair"] = signature["paired_batches"].clone();
    data["comparison_status"] = json!("keys_equal");
    data["comparison_promoted"] = json!(true);
    data["gpu_telemetry"]["32"] = data["gpu_telemetry"]["16"].clone();
    let rows = data["records"].as_array_mut().unwrap();
    for row in &mut *rows {
        row["key_protocol"] = json!("scorer-keys-v1");
        row["sample_protocol"] = json!("observed-range-v1");
        row["repeats"] = json!(2);
        row["seconds"] = json!([0.1, 0.1]);
        row["executor"] = json!("libtorch_eager");
        row["readout"] = json!("cutlass");
    }
    for mut row in rows.clone() {
        row["batch"] = json!(32);
        row["seconds"] = json!([0.05, 0.05]);
        rows.push(row);
    }
    let path = std::env::temp_dir().join(format!("beam-pair-cache-{}.json", std::process::id()));
    let hit = || read_inference(&path, &signature, 32, Some(&free)).unwrap().is_some();
    write_inference(&path, &data, &signature, 32).unwrap();
    assert!(hit());
    for fault in ["readout", "overlap", "probe_pair", "declared", "untagged", "tail", "extra"] {
        let mut bad = data.clone();
        match fault {
            "readout" => bad["records"][2]["readout"] = json!("libtorch"),
            "overlap" => bad["records"][2]["seconds"][0] = json!(0.1),
            "declared" => {
                bad["records"][0]["repeats"] = json!(3);
                bad["records"][0]["seconds"] = json!([0.1, 0.1, 0.1]);
            }
            "untagged" => {
                let row = bad["records"][2].as_object_mut().unwrap();
                row.remove("sample_protocol");
                row.remove("repeats");
                row.insert("seconds".into(), json!(vec![0.05; 7]));
            }
            "tail" => bad["records"][2]["eager_dispatch_seconds"] = json!({"1":[0.01]}),
            "extra" => bad["records"][2]["seconds"] = json!([0.05, 0.05, 0.05]),
            _ => { bad.as_object_mut().unwrap().remove("probe_pair"); }
        }
        fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(!hit(), "{fault}");
    }
    fs::remove_file(path).unwrap();
}

#[test]
fn native_timing_receipts_keep_float_bits_and_content_keys_across_json_cache() {
    // Real GPU receipt values that drifted one ULP under the default parser,
    // invalidating a full-step cache on every otherwise compatible read.
    let values = [0.014777312278747559f64, 0.009699328422546387f64];
    let original = json!({"timings":values});
    let restored: Value = serde_json::from_slice(&serde_json::to_vec(&original).unwrap()).unwrap();
    for (index, expected) in values.iter().enumerate() {
        assert_eq!(
            expected.to_bits(),
            restored["timings"][index].as_f64().unwrap().to_bits()
        );
    }
    assert_eq!(cache_key(&original).unwrap(), cache_key(&restored).unwrap());
}

#[test]
fn artifacts_hash_bound_and_cache_requires_complete_evidence() {
    let root = std::env::temp_dir().join(format!("beam-cache-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let model = root.join("model.bin");
    fs::write(&model, b"abc").unwrap();
    let digest = sha256_file(&model).unwrap();
    assert_eq!(
        digest,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let artifact = Artifact {
        path: model.clone(),
        sha256: digest,
        bytes: Some(3),
    };
    artifact.verify().unwrap();
    fs::write(&model, b"abd").unwrap();
    assert!(artifact.verify().is_err());
    let (signature, data, free) = fixture();
    let path = root.join("profile.json");
    write_inference(&path, &data, &signature, 32).unwrap();
    let hit = read_inference(&path, &signature, 32, Some(&free))
        .unwrap()
        .unwrap();
    assert_eq!(hit["cache_hit"], true);
    assert!((hit["estimate"]["median"].as_f64().unwrap() - 0.1 / 258.).abs() < 1e-12);
    for capacity in [15, 130] {
        let mut claimed = data.clone();
        claimed["signature"]["probe_capacity"] = json!(capacity);
        assert!(write_inference(&path, &claimed, &claimed["signature"], 32).is_err());
    }
    let mut lifted = free.clone();
    lifted.insert("a".into(), 8001);
    assert!(read_inference(&path, &signature, 32, Some(&lifted))
        .unwrap()
        .is_none());
    assert!(read_inference(&path, &signature, 32, None)
        .unwrap()
        .is_none());
    assert!(
        read_inference(&path, &json!({"other":"identity"}), 32, Some(&free))
            .unwrap()
            .is_none()
    );
    for mutate in 0..5 {
        let mut bad = data.clone();
        match mutate {
            0 => bad["records"][1]["device"] = json!(0),
            1 => bad["records"][0]["numeric_error"] = json!(1),
            2 => bad["gpu_telemetry"]["16"]["samples"][1][0]["throttled"] = json!(true),
            3 => bad["reserve_bytes"] = json!(1),
            _ => bad["records"][0]["seconds"] = json!([0.1, 0.1]),
        }
        fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(
            read_inference(&path, &signature, 32, Some(&free))
                .unwrap()
                .is_none(),
            "{mutate}"
        );
        assert!(write_inference(&path, &bad, &signature, 32).is_err());
    }
    fs::write(&path, b"{broken").unwrap();
    assert!(read_inference(&path, &signature, 32, Some(&free))
        .unwrap()
        .is_none());
    assert_eq!(
        cache_key(&json!({"b":2,"a":1})).unwrap(),
        cache_key(&json!({"a":1,"b":2})).unwrap()
    );
    fs::remove_dir_all(root).unwrap();
}
