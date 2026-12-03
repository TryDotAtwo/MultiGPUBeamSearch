use crate::{
    atomic_json,
    native_layout::{Geometry, PermutationLayout, EXPECTED_GEOMETRY_ENV},
    resident_image::{ImageDigests, LoadedImage},
    Error, Receipt, Request, Result,
};
use beam_core::{Rank, SearchConfig};
use beam_native_sys::NativeLibrary;
use std::{env, fs, path::Path, thread, time::Duration};

fn number(name: &str, default: u32) -> Result<u32> {
    env::var(name).map_or(Ok(default), |s| {
        s.parse()
            .map_err(|_| Error::Message(format!("invalid {name}")))
    })
}
/// Coarse bridge used by a single isolated rank process. All mailbox polling
/// and process supervision live in Rust; native C++ owns the GPU search loop.
pub fn run_native_worker(library: &NativeLibrary, args: &[String], root: &Path) -> Result<()> {
    run_worker(library, args, root, None)
}

#[cfg(target_os = "linux")]
pub fn run_attested_native_worker(
    library: &crate::resident_image::VerifiedLibrary,
    args: &[String],
    root: &Path,
) -> Result<()> {
    run_worker(&library.library, args, root, Some(library.digests()))
}

fn run_worker(
    library: &NativeLibrary,
    args: &[String],
    root: &Path,
    digests: Option<&ImageDigests>,
) -> Result<()> {
    if args.len() != 4 && args.len() != 6 {
        return Err(Error::Message(
            "worker requires puzzle/depth/beam [world/rank]".into(),
        ));
    }
    let positional = |index: usize, default: u32| -> Result<u32> {
        args.get(index).map_or(Ok(default), |s| {
            s.parse()
                .map_err(|_| Error::Message("invalid rank argument".into()))
        })
    };
    let world = number("WORLD_SIZE", positional(4, 1)?)?;
    let rank = number("RANK", positional(5, 0)?)?;
    let layout = PermutationLayout::from(library.layout()?);
    let domain = match env::var(EXPECTED_GEOMETRY_ENV) {
        Ok(value) => {
            let expected: Geometry = serde_json::from_str(&value)?;
            layout.checked_domain(
                expected.state_len,
                expected.move_count,
                expected.state_alignment.unwrap_or(layout.state_alignment),
            )?
        }
        Err(env::VarError::NotPresent) => layout.domain()?,
        Err(error) => return Err(Error::Message(format!("invalid native geometry: {error}"))),
    };
    let config = SearchConfig {
        domain,
        beam_width: args[3]
            .parse()
            .map_err(|_| Error::Message("invalid beam width".into()))?,
        max_depth: args[2]
            .parse()
            .map_err(|_| Error::Message("invalid depth".into()))?,
        rank: Rank::new(
            world,
            rank,
            number("LOCAL_WORLD_SIZE", world)?,
            number("LOCAL_RANK", rank)?,
        )?,
    };
    config.validate()?;
    let root = root.canonicalize()?;
    let owner = beam_native_sys::parent_process_id();
    let stopped = || root.join("stop").exists() || beam_native_sys::parent_process_id() != owner;
    let mut context = library.context()?;
    if let Some(hash) = env::var_os("BEAM_EXPECTED_GRAPH_HASH") {
        let hash = hash
            .into_string()
            .map_err(|_| Error::Message("expected graph hash is not valid UTF-8".into()))?;
        context.set_graph_hash(&hash)?;
    } else if env::var("BEAM_REQUIRE_LOADED_GRAPH_BINDING").as_deref() == Ok("1") {
        return Err(Error::Message("missing expected graph hash".into()));
    }
    context.set_history(Box::<crate::history::HistoryService>::default())?;
    let _ =
        context.set_depth_control(Box::<crate::depth_control::NativeDepthController>::default())?;
    context.prepare(args)?;
    while !context.wait(Duration::from_millis(20))? {
        if stopped() {
            context.cancel()?;
            return Ok(());
        }
    }
    if context.status()?.phase != 2 {
        return Err(Error::Message(
            "native engine exited before session preparation".into(),
        ));
    }
    for sequence in 0..u64::MAX {
        let path = root.join(format!("request-{sequence}.json"));
        while !path.exists() {
            if stopped() {
                context.cancel()?;
                return Ok(());
            }
            thread::sleep(Duration::from_millis(10));
        }
        if stopped() {
            context.cancel()?;
            return Ok(());
        }
        if fs::metadata(&path)?.len() > 65536 {
            return Err(Error::Message("resident request too large".into()));
        }
        let request: Request = serde_json::from_slice(&fs::read(path)?)?;
        if request.sequence != sequence || request.start.len() != layout.state_len as usize {
            return Err(Error::Message(
                "resident request sequence/state length mismatch".into(),
            ));
        }
        context.submit(sequence, &request.start, &request.run_dir)?;
        while !context.wait(Duration::from_millis(20))? {
            if stopped() {
                context.cancel()?;
                return Ok(());
            }
        }
        if context.status()?.completed_jobs != sequence + 1 {
            return Err(Error::Message(
                "native engine did not complete the submitted job".into(),
            ));
        }
        atomic_json(
            &root.join(format!("done-{sequence}-{rank}.json")),
            &Receipt {
                sequence,
                rank,
                image: digests.cloned().map(|digests| LoadedImage {
                    pid: std::process::id(),
                    digests,
                }),
            },
        )?;
    }
    Err(Error::Message("request sequence overflow".into()))
}
