//! The SuprRigs link as a static library with a C interface, for miners not written in Rust.
//! Same behaviour as in Suprminer: report only, or (with master control) a supervisor that runs
//! the miner as a child, starts / stops / restarts it for the paired master, starts it on a coin
//! the master names and applies card settings. See include/suprrigs.h.
use std::ffi::{c_char, c_int, CStr, OsString};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use suprrigs_agent::nvml;
use suprrigs_agent::{Config, Source};
use suprrigs_proto::msg::{Action, CardTune, Hello, Job, Telemetry};

/// Set for the miner a supervisor has started: `ADDR/TOKEN` of the supervisor's local port.
const CHILD_ENV: &str = "SUPRRIGS_SUPERVISOR";

#[repr(C)]
pub struct COpts { miner: *const c_char, version: *const c_char, host: *const c_char, discover: c_int, relearn: c_int }
#[repr(C)]
pub struct CJobOpts { algo: *const c_char, pool: *const c_char, user: *const c_char, pass: *const c_char, replace: *const c_char }

fn text(p: *const c_char) -> String { if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() } }

#[derive(Clone, Default)]
struct Ident { miner: String, version: String }
#[derive(Clone, Default)]
struct JobOpts { algo: String, pool: String, user: String, pass: String, replace: Vec<String> }
struct Launch { args: Vec<OsString>, opts: JobOpts }
static IDENT: OnceLock<Ident> = OnceLock::new();
static LAUNCH: OnceLock<Launch> = OnceLock::new();
static LAST: Mutex<Option<(Instant, Telemetry)>> = Mutex::new(None);
static CHILD_LINK: Mutex<Option<TcpStream>> = Mutex::new(None);

fn config(o: &COpts, control: bool) -> Config {
    let host = text(o.host);
    Config { host: (!host.is_empty()).then_some(host), discover: o.discover != 0, allow_control: control, relearn: o.relearn != 0, state_dir: Config::default_state_dir() }
}
fn ident(o: &COpts) { let _ = IDENT.set(Ident { miner: text(o.miner), version: text(o.version) }); }
fn hello() -> Hello {
    let i = IDENT.get().cloned().unwrap_or_default();
    Hello { hostname: suprrigs_agent::hw::hostname(), miner: i.miner, miner_version: i.version, instance: format!("pid {}", std::process::id()), ..Default::default() }
}

struct Direct;
impl Source for Direct {
    fn hello(&self) -> Hello { hello() }
    fn telemetry(&self) -> Telemetry {
        match &*LAST.lock().unwrap() { Some((at, t)) if at.elapsed() < Duration::from_secs(15) => t.clone(), _ => Telemetry { state: "starting".into(), ..Default::default() } }
    }
    fn command(&self, _: &Action) -> Result<String, String> { Err("this miner runs without --allow-master-control".into()) }
    fn log(&self, line: &str) { println!("[SuprRigs] {line}"); }
}

/// 1 in a miner that a supervising process has started.
#[no_mangle]
pub extern "C" fn suprrigs_is_child() -> c_int { std::env::var_os(CHILD_ENV).is_some() as c_int }

/// Report-only link in this process; in a supervised miner, the hand-over of the readings to the supervisor.
#[no_mangle]
pub extern "C" fn suprrigs_report_start(o: *const COpts) {
    if o.is_null() { return; }
    let o = unsafe { &*o };
    ident(o);
    if let Ok(v) = std::env::var(CHILD_ENV) {
        let Some((addr, token)) = v.split_once('/') else { return };
        if let Ok(mut s) = TcpStream::connect(addr) {
            let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
            if writeln!(s, "{token}").is_ok() { *CHILD_LINK.lock().unwrap() = Some(s); return; }
        }
        gone();
        return;
    }
    suprrigs_agent::spawn(config(o, false), Arc::new(Direct));
}

/// When the supervisor is gone the miner stops as after Ctrl-C, so nothing mines unwatched.
fn gone() {
    println!("[SuprRigs] the supervising process is gone: stopping");
    #[cfg(unix)]
    unsafe { libc::raise(libc::SIGINT); }
    #[cfg(not(unix))]
    std::process::exit(0);
}

/// The miner's readings as one JSON object (see suprrigs.h); call every two seconds.
#[no_mangle]
pub extern "C" fn suprrigs_report(json: *const c_char) {
    let line = text(json);
    let Ok(t) = serde_json::from_str::<Telemetry>(&line) else { return };
    let mut link = CHILD_LINK.lock().unwrap();
    if let Some(s) = link.as_mut() {
        if writeln!(s, "{}", serde_json::to_string(&t).unwrap_or_default()).is_err() { *link = None; drop(link); gone(); }
        return;
    }
    drop(link);
    if std::env::var_os(CHILD_ENV).is_none() { *LAST.lock().unwrap() = Some((Instant::now(), t)); }
}

struct Sup {
    /// Card settings in force, what the cards had before, and a note for the operator.
    tuning: String,
    saved: Vec<nvml::Saved>,
    note: String,
    /// A settings change is under way: the miner is down on purpose.
    tuning_now: bool,
    /// What the master told this rig to mine; None = the coin of the command line.
    job: Option<Job>,
    /// The command line names a coin of its own.
    has_own: bool,
    child: Option<Child>,
    last: Option<(Instant, Telemetry)>,
    stopped: bool,
    respawn: bool,
    restarts: u32,
    env: String,
}

/// Starts the miner: with the options of this process, and for a job from the master with the
/// job's coin, pool and login in place of the command line's. Nothing else can be set from afar.
/// Exit status of a supervised miner that wants to be started anew (where it cannot replace
/// itself in place): the supervisor starts the replacement and keeps track of it.
const RESTART_CODE: i32 = 76;
static RESTARTED_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn restarted_at() -> Option<u64> { match RESTARTED_AT.load(Ordering::SeqCst) { 0 => None, t => Some(t) } }

fn spawn_miner(env: &str, job: Option<&Job>) -> std::io::Result<Child> {
    let l = LAUNCH.get().ok_or_else(|| std::io::Error::other("no command line"))?;
    let mut args: Vec<OsString> = Vec::new();
    let mut it = l.args.iter().cloned();
    while let Some(a) = it.next() {
        let t = a.to_string_lossy().to_string();
        if t == "--idle" { continue; }
        if job.is_some() {
            if l.opts.replace.iter().any(|o| *o == t) { it.next(); continue; }
            if l.opts.replace.iter().any(|o| o.starts_with("--") && t.starts_with(&format!("{o}="))) { continue; }
        }
        args.push(a);
    }
    if let Some(j) = job {
        for (k, v) in [(&l.opts.algo, &j.algo), (&l.opts.pool, &j.pool), (&l.opts.user, &j.user), (&l.opts.pass, &j.pass)] { if !k.is_empty() { args.push(k.into()); args.push(v.into()); } }
    }
    let mut c = Command::new(std::env::current_exe()?);
    c.args(args).env(CHILD_ENV, env);
    if let Some(at) = restarted_at() { c.env("SUPRRIGS_RESTARTED_AT", at.to_string()); }
    c.spawn()
}

fn job_ok(j: &Job) -> Result<(), String> {
    let plain = |s: &str| !s.is_empty() && !s.starts_with('-') && !s.chars().any(|c| c.is_whitespace() || c.is_control());
    if !j.algo.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') { return Err("the job names no valid algorithm".into()); }
    if !plain(&j.pool) || !j.pool.contains("://") { return Err("the job names no valid pool address".into()); }
    if !plain(&j.user) || !plain(&j.pass) { return Err("the job's login or password is not valid".into()); }
    Ok(())
}

/// Asks the miner to end as after Ctrl-C, so cards and pool links are released cleanly.
/// Set by SIGTERM / SIGHUP (a service stop, a closed terminal): the supervisor ends the miner and
/// puts the card settings back exactly as after Ctrl-C.
static TERM: AtomicBool = AtomicBool::new(false);
#[cfg(unix)]
extern "C" fn on_term(_: libc::c_int) { TERM.store(true, Ordering::SeqCst); }
fn watch_term() {
    #[cfg(unix)]
    unsafe {
        let h = on_term as extern "C" fn(libc::c_int) as libc::sighandler_t;
        libc::signal(libc::SIGTERM, h);
        libc::signal(libc::SIGHUP, h);
    }
}

fn ask_to_stop(c: &mut Child) {
    #[cfg(unix)]
    unsafe { libc::kill(c.id() as i32, libc::SIGINT); }
    #[cfg(not(unix))]
    { let _ = c.kill(); }
}

fn is_root() -> bool {
    #[cfg(unix)]
    { unsafe { libc::geteuid() == 0 } }
    #[cfg(not(unix))]
    { false }
}

/// Before this process ends, the cards get back what they had.
fn restore_cards(g: &mut Sup) {
    if let Some(n) = nvml::get() { for s in g.saved.drain(..) { n.restore(&s); } }
    g.tuning.clear();
}

struct Supervised(Arc<Mutex<Sup>>);
impl Source for Supervised {
    fn hello(&self) -> Hello { hello() }
    fn telemetry(&self) -> Telemetry {
        let g = self.0.lock().unwrap();
        let mut t = match (&g.child, &g.last) {
            (Some(_), Some((at, t))) if at.elapsed() < Duration::from_secs(15) => t.clone(),
            (Some(_), _) => Telemetry { state: "starting".into(), ..Default::default() },
            (None, _) => Telemetry { state: if g.stopped && g.job.is_none() && !g.has_own { "idle: waiting to be started from SuprRigs".into() } else if g.stopped { "idle: stopped".into() } else { "stopped".into() }, ..Default::default() },
        };
        t.restarts = g.restarts;
        t.tuning = g.tuning.clone();
        t.note = g.note.clone();
        t.job = g.job.as_ref().map(|j| j.name.clone()).unwrap_or_default();
        if g.tuning_now { t.state = "applying card settings".into(); }
        t
    }
    fn can_run_jobs(&self) -> bool { true }
    /// Mine what the master names: ends the running miner, then starts it on the job.
    fn run_job(&self, job: &Job) -> Result<String, String> {
        job_ok(job)?;
        let mut g = self.0.lock().unwrap();
        if g.tuning_now { return Err("a settings change is under way; try again in a moment".into()); }
        let g = &mut *g;
        g.job = Some(job.clone()); g.stopped = false; g.note.clear();
        match g.child.as_mut() {
            Some(c) => { g.respawn = true; ask_to_stop(c); Ok(format!("switching to {}", job.name)) }
            None => { let c = spawn_miner(&g.env, g.job.as_ref()).map_err(|e| format!("cannot start the miner: {e}"))?; g.child = Some(c); g.last = None; Ok(format!("mining {} started", job.name)) }
        }
    }
    fn can_tune(&self) -> bool { is_root() && nvml::get().is_some_and(|n| n.card_count() > 0) }
    /// Stops the miner, sets the cards, starts the miner again: settings take effect on a fresh
    /// start, and a setting a card refuses never meets a running miner.
    fn tune(&self, profile: &str, cards: &[CardTune]) -> Result<String, String> {
        if !is_root() { return Err("card settings need the miner to run as root".into()); }
        let n = nvml::get().ok_or("no NVIDIA driver library on this rig")?;
        {
            let mut g = self.0.lock().unwrap();
            if g.tuning_now { return Err("a settings change is already under way".into()); }
            g.tuning_now = true; g.respawn = false;
            if let Some(c) = g.child.as_mut() { ask_to_stop(c); }
        }
        let count = cards.len();
        let (sup, profile, cards) = (self.0.clone(), profile.to_string(), cards.to_vec());
        std::thread::spawn(move || {
            let t0 = Instant::now();
            while sup.lock().unwrap().child.is_some() && t0.elapsed() < Duration::from_secs(90) { std::thread::sleep(Duration::from_millis(200)); }
            let mut g = sup.lock().unwrap();
            if g.child.is_some() { g.note = "card settings not changed: the miner did not stop".into(); g.tuning_now = false; return; }
            for s in g.saved.drain(..) { n.restore(&s); }
            let mut errs = Vec::new();
            for c in &cards {
                match n.apply(c) { Ok(s) => g.saved.push(s), Err(e) => errs.push(format!("GPU {} {}: {e}", c.index, c.name)) }
            }
            g.tuning = if g.saved.is_empty() { String::new() } else { profile };
            g.note = if errs.is_empty() { String::new() } else { format!("card settings refused, card left as it was: {}", errs.join(" | ")) };
            for e in &errs { println!("[SuprRigs] {e}"); }
            println!("[SuprRigs] card settings: {}", if g.tuning.is_empty() { "the cards have their own settings again".to_string() } else { format!("\"{}\" on {} card(s)", g.tuning, g.saved.len()) });
            if !g.stopped {
                match spawn_miner(&g.env, g.job.as_ref()) { Ok(c) => { g.child = Some(c); g.last = None; } Err(e) => g.note = format!("cannot start the miner: {e}") }
            }
            g.tuning_now = false;
        });
        Ok(if count == 0 { "putting the cards back to their own settings".into() } else { format!("applying settings on {count} card(s)") })
    }
    fn command(&self, a: &Action) -> Result<String, String> {
        let mut g = self.0.lock().unwrap();
        match a {
            Action::Stop => {
                let g = &mut *g;
                g.stopped = true; g.respawn = false;
                match g.child.as_mut() { Some(c) => { ask_to_stop(c); Ok("mining is stopping".into()) } None => Ok("mining was already stopped".into()) }
            }
            Action::Start => {
                if g.tuning_now { return Err("a settings change is under way; try again in a moment".into()); }
                if g.child.is_none() && g.job.is_none() && !g.has_own { return Err("this rig runs in idle mode without a coin of its own: choose a mining profile to start it".into()); }
                if g.child.is_some() { return if g.stopped { g.stopped = false; g.respawn = true; Ok("mining starts again as soon as the miner has ended".into()) } else { Err("the miner is already running".into()) }; }
                let c = spawn_miner(&g.env, g.job.as_ref()).map_err(|e| format!("cannot start the miner: {e}"))?;
                g.child = Some(c); g.stopped = false; g.last = None;
                Ok("mining started".into())
            }
            Action::Restart => {
                if g.tuning_now { return Err("a settings change is under way; try again in a moment".into()); }
                if g.child.is_none() && g.job.is_none() && !g.has_own { return Err("this rig runs in idle mode without a coin of its own: choose a mining profile to start it".into()); }
                g.restarts += 1; g.stopped = false;
                let g = &mut *g;
                match g.child.as_mut() {
                    Some(c) => { g.respawn = true; ask_to_stop(c); Ok("the miner is restarting".into()) }
                    None => { let c = spawn_miner(&g.env, g.job.as_ref()).map_err(|e| format!("cannot start the miner: {e}"))?; g.child = Some(c); g.last = None; Ok("mining started".into()) }
                }
            }
        }
    }
    fn log(&self, line: &str) { println!("[SuprRigs] {line}"); }
}

/// Runs the miner as a child and keeps the link to the master. Returns the exit code to use
/// when the miner has ended by itself or this process was asked to end.
#[no_mangle]
pub extern "C" fn suprrigs_supervise(o: *const COpts, j: *const CJobOpts, idle: c_int, has_own: c_int, argc: c_int, argv: *const *const c_char) -> c_int {
    if o.is_null() || argv.is_null() { return 1; }
    let o = unsafe { &*o };
    ident(o);
    let opts = if j.is_null() { JobOpts::default() } else { let j = unsafe { &*j };
        JobOpts { algo: text(j.algo), pool: text(j.pool), user: text(j.user), pass: text(j.pass), replace: text(j.replace).split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect() } };
    let args: Vec<OsString> = (1..argc.max(1) as usize).map(|i| text(unsafe { *argv.add(i) }).into()).collect();
    let _ = LAUNCH.set(Launch { args, opts });
    let (idle, has_own) = (idle != 0, has_own != 0);
    let listener = match TcpListener::bind("127.0.0.1:0") { Ok(l) => l, Err(e) => { eprintln!("[SuprRigs] cannot open a local port: {e}"); return 1; } };
    let token = suprrigs_proto::link::generate_keypair().map(|k| hex::encode(k.0)).unwrap_or_default();
    let env = format!("{}/{}", listener.local_addr().map(|a| a.to_string()).unwrap_or_default(), token);
    let sup = Arc::new(Mutex::new(Sup { tuning: String::new(), saved: Vec::new(), note: String::new(), tuning_now: false, job: None, has_own, child: None, last: None, stopped: false, respawn: false, restarts: 0, env: env.clone() }));
    {
        let sup = sup.clone();
        std::thread::spawn(move || for s in listener.incoming().flatten() {
            let (sup, token) = (sup.clone(), token.clone());
            std::thread::spawn(move || {
                let mut lines = BufReader::new(s).lines();
                if lines.next().and_then(|l| l.ok()).as_deref() != Some(token.as_str()) { return; }
                for l in lines.map_while(|l| l.ok()) {
                    if let Ok(t) = serde_json::from_str::<Telemetry>(&l) { sup.lock().unwrap().last = Some((Instant::now(), t)); }
                }
            });
        });
    }
    let quit = Arc::new(AtomicBool::new(false));
    { let q = quit.clone(); let _ = ctrlc::set_handler(move || q.store(true, Ordering::SeqCst)); }
    watch_term();
    println!("[SuprRigs] master control is allowed: this process supervises the miner and starts or stops it for the paired master");
    if idle {
        sup.lock().unwrap().stopped = true;
        println!("[SuprRigs] idle mode: not mining; waiting to be started from SuprRigs");
    } else {
        match spawn_miner(&env, None) { Ok(c) => sup.lock().unwrap().child = Some(c), Err(e) => { eprintln!("[SuprRigs] cannot start the miner: {e}"); return 1; } }
    }
    suprrigs_agent::spawn(config(o, true), Arc::new(Supervised(sup.clone())));
    let mut quit_at: Option<Instant> = None;
    let mut nudged = false;
    loop {
        std::thread::sleep(Duration::from_millis(200));
        let term = TERM.load(Ordering::SeqCst);
        if term { quit.store(true, Ordering::SeqCst); }
        let mut g = sup.lock().unwrap();
        let ended = match g.child.as_mut() { Some(c) => c.try_wait().ok().flatten(), None => None };
        if let Some(status) = ended {
            g.child = None; g.last = None;
            if quit.load(Ordering::SeqCst) { restore_cards(&mut g); return status.code().unwrap_or(0); }
            if g.tuning_now { continue; }
            if status.code() == Some(RESTART_CODE) && !g.stopped {
                RESTARTED_AT.store(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0), Ordering::SeqCst);
                g.respawn = true;
            }
            if g.respawn {
                g.respawn = false;
                match spawn_miner(&g.env, g.job.as_ref()) { Ok(c) => g.child = Some(c), Err(e) => eprintln!("[SuprRigs] cannot start the miner: {e}") }
            } else if !g.stopped && (g.job.is_some() || idle) {
                // In idle mode the rig stays reachable: a miner that ends by itself leaves it idle, with the reason.
                g.stopped = true;
                g.note = format!("the miner ended by itself (exit code {}); the rig is idle", status.code().map_or("?".to_string(), |c| c.to_string()));
                println!("[SuprRigs] {}", g.note);
            } else if !g.stopped {
                // The miner ended by itself (fault or finished): behave as an unsupervised miner does.
                restore_cards(&mut g);
                return status.code().unwrap_or(1);
            } else { println!("[SuprRigs] mining is stopped by the master; this process keeps reporting"); }
        }
        if quit.load(Ordering::SeqCst) {
            if g.tuning_now { continue; }
            if g.child.is_none() { restore_cards(&mut g); return 0; }
            let Some(c) = g.child.as_mut() else { return 0 };
            // Ctrl-C in a terminal reaches the miner too; a signal sent only to this process does not.
            let at = *quit_at.get_or_insert_with(Instant::now);
            // SIGTERM does not come from a terminal: ask the miner at once.
            if !nudged && (term || at.elapsed() > Duration::from_secs(5)) { nudged = true; ask_to_stop(c); }
        }
    }
}
