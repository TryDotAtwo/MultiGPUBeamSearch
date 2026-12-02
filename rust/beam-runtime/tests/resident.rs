use beam_runtime::ResidentWorkers;
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

struct Temporary(PathBuf);
impl Temporary {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "beam-runtime-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn workers(root: &Temporary, mode: &str) -> ResidentWorkers {
    let script = r#"
import os,json,time,pathlib,sys
d=pathlib.Path(os.environ['BEAM_SESSION_DIR']);r=int(os.environ['RANK']);n=0
while not (d/'stop').exists():
 p=d/f'request-{n}.json'
 if not p.exists():time.sleep(.005);continue
 if sys.argv[1]=='fail' and r==1:sys.exit(19)
 if sys.argv[1]=='stall':time.sleep(30)
 q=json.loads(p.read_text());out=pathlib.Path(q['run_dir'])
 (out/f'resident-rank-{r}.log').write_text(f'sequence={n} state={q["start"]}')
 p=d/f'done-{n}-{r}.json';t=p.with_suffix('.tmp')
 t.write_text(json.dumps(dict(sequence=n,rank=r)));t.replace(p);n+=1
"#;
    let env: BTreeMap<String, String> = std::env::vars().collect();
    ResidentWorkers::launch(
        &["python3".into(), "-c".into(), script.into(), mode.into()],
        2,
        &root.0.join("session"),
        &root.0,
        &env,
    )
    .unwrap()
}
#[test]
fn repeated_jobs_keep_rank_pids_and_merge_logs() {
    let root = Temporary::new();
    let mut group = workers(&root, "ok");
    let pids = group.pids();
    for n in 0..2 {
        let run = root.0.join(format!("run-{n}"));
        fs::create_dir(&run).unwrap();
        group
            .submit(&[1, 2, 3], &run, Duration::from_secs(5))
            .unwrap();
        let log = fs::read_to_string(run.join("native.log")).unwrap();
        assert!(log.contains("[rank 0]"));
        assert!(log.contains("[rank 1]"));
        assert!(log.contains(&format!("sequence={n}")));
        assert_eq!(group.pids(), pids);
    }
    assert_eq!(group.sequence(), 2);
    group.close().unwrap();
    assert!(group.is_closed());
    assert!(group.submit(&[1], &root.0, Duration::from_secs(1)).is_err());
}
#[test]
fn a_failed_rank_closes_the_entire_owned_group() {
    let root = Temporary::new();
    let mut group = workers(&root, "fail");
    let error = group
        .submit(&[1], &root.0, Duration::from_secs(5))
        .unwrap_err();
    assert!(error.to_string().contains("exited"));
    assert!(group.is_closed());
}
#[test]
fn timeout_and_cancellation_are_terminal() {
    let root = Temporary::new();
    let mut group = workers(&root, "stall");
    let error = group
        .submit(&[1], &root.0, Duration::from_millis(100))
        .unwrap_err();
    assert!(error.to_string().contains("timed out"));
    assert!(group.is_closed());
    let second = Temporary::new();
    let mut group = workers(&second, "ok");
    group
        .cancellation()
        .store(true, std::sync::atomic::Ordering::Release);
    let error = group
        .submit(&[1], &second.0, Duration::from_secs(1))
        .unwrap_err();
    assert!(error.to_string().contains("cancelled"));
    let session_dir = second.0.join("session");
    assert!(!session_dir.join("request-0.json").exists());
    assert!(!session_dir.join("request-0.tmp").exists());
    assert!(group.is_closed());
}

#[cfg(target_os = "linux")]
#[test]
fn a_failed_rank_closes_its_live_descendant() {
    use std::{io::Read, os::unix::net::UnixListener};

    let root = Temporary::new();
    let socket = root.0.join("descendant.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    listener.set_nonblocking(true).unwrap();
    let script = r#"
import os, pathlib, subprocess, sys, time
session = pathlib.Path(os.environ['BEAM_SESSION_DIR'])
if os.environ['RANK'] == '1':
    while not (session / 'request-0.json').exists():
        time.sleep(.005)
    descendant = subprocess.Popen([sys.executable, '-c', '''
import os, socket, sys
assert os.getpgrp() == int(sys.argv[2])
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
    stream.settimeout(15)
    stream.connect(sys.argv[1])
    print('ready', flush=True)
    stream.recv(1)
''', sys.argv[1], str(os.getpid())], stdout=subprocess.PIPE)
    sys.exit(19 if descendant.stdout.readline() == b'ready\n' else 20)
while not (session / 'stop').exists():
    time.sleep(.005)
"#;
    let env = std::env::vars().collect();
    let command = [
        "python3".into(),
        "-c".into(),
        script.into(),
        socket.into_os_string().into_string().unwrap(),
    ];
    let mut group =
        ResidentWorkers::launch(&command, 2, &root.0.join("session"), &root.0, &env).unwrap();
    let error = group
        .submit(&[1], &root.0, Duration::from_secs(5))
        .unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("resident worker exited") && message.contains("Some(19)"),
        "{message}"
    );
    assert!(group.is_closed());
    let codes = group.exit_codes().unwrap();
    assert!(codes.iter().all(Option::is_some));
    assert_eq!(codes[1], Some(19));

    // The descendant has connected before its leader exits. It sends no bytes
    // and waits for the supervisor to close its end of the socket.
    let (mut stream, _) = listener.accept().expect("descendant connected before exit");
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut byte = [0];
    match stream.read(&mut byte) {
        Ok(0) => {}
        result => panic!("failed rank left its descendant socket open: {result:?}"),
    }
}
