//! biowave_mouse: standalone EMG mouse controller (Rust port of code/apps/mouse_controller.py).
//!
//! receive (Wi-Fi UDP or USB, BWIM v1/v2) -> causal filter -> 231 features -> model
//! -> confidence/margin gate + vote/debounce + click refractory -> cursor.
//!
//! Safety rules kept from the Python app: control starts OFF and is toggled by the user;
//! any quality or packet-continuity failure switches it OFF; a gap requires a whole new
//! ring buffer of clean samples; a cursor parked in a screen corner switches it OFF.

mod classifier;
mod control;
mod pipeline;

use biowave_core::gating::{DecisionConfig, DecisionEngine};
use biowave_core::bwim_protocol::{EMG_CHANNELS, TOTAL_CHANNELS};
use biowave_core::ring_buffer::{Ingest, IngestConfig, Item};
use classifier::Classifier;
use pipeline::{Pipeline, PipelineConfig, WindowEvent};
use std::collections::HashMap;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const WIFI_STREAM_PORT: u16 = 5000;
const USB_BAUD: u32 = 921_600;
const KEEPALIVE: Duration = Duration::from_secs(2);
const PLACEHOLDER_KEY: &str = "CHANGE_THIS_TO_A_LONG_RANDOM_KEY";
const MOUSE_ACTIONS: [&str; 8] = ["Ignore", "Move Up", "Move Down", "Move Left", "Move Right", "Left Click", "Right Click", "Double Click"];

const USAGE: &str = "\
biowave_mouse: control the mouse cursor with the BioWave EMG armband

USAGE:
  biowave_mouse --model MODEL.bwmodel.json (--wifi DEVICE_IP | --usb PORT | --listen) [options]

SOURCES:
  --wifi IP           Stream over Wi-Fi from the armband at IP (authenticated START/PING/STOP)
  --usb PORT          Stream over USB (e.g. /dev/cu.usbserial-0001 or COM5)
  --listen            Only listen on the UDP stream port (simulator or a device started elsewhere)

OPTIONS:
  --key KEY           Device access key (default: $BIOWAVE_DEVICE_KEY or --secret-file)
  --secret-file PATH  JSON file with \"device_access_key\" (default: code/device_secret.json)
  --port N            UDP stream port (default 5000)
  --baud N            USB baud rate (default 921600)
  --rest-sec N        REST calibration seconds, 3-10 (default 3)
  --flex-sec N        FLEX calibration seconds, 3-10 (default 3)
  --confidence PCT    Minimum confidence, 10-99.9 (default 65)
  --margin PCT        Minimum top-1 minus top-2 margin, 0-50 (default 10)
  --debounce N        Consistent windows before acting, 1-10 (default 3)
  --refractory S      Click refractory seconds, 0.1-5 (default 0.8)
  --speed PX          Cursor step in pixels, 1-150 (default 30)
  --cooldown S        Click cooldown seconds, 0.1-5 (default 1.0)
  --map CLASS=ACTION  Override a gesture's action (repeatable). Actions: Ignore, Move Up,
                      Move Down, Move Left, Move Right, Left Click, Right Click, Double Click
  --dry-run           Print actions instead of moving the cursor
  --verbose           Print every prediction
  -h, --help          This text

KEYS (type, then Enter):  c = calibrate   Enter = mouse control on/off   q = quit
";

enum Source {
    Wifi(IpAddr),
    Usb(String),
    Listen,
}

struct Args {
    model: PathBuf,
    source: Source,
    key: Option<String>,
    secret_file: PathBuf,
    port: u16,
    baud: u32,
    rest_s: f64,
    flex_s: f64,
    decision: DecisionConfig,
    speed: i32,
    cooldown_s: f64,
    map: Vec<(String, String)>,
    dry_run: bool,
    verbose: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut model = None;
    let mut source = None;
    let mut a = Args {
        model: PathBuf::new(),
        source: Source::Listen,
        key: std::env::var("BIOWAVE_DEVICE_KEY").ok().filter(|k| !k.is_empty()),
        secret_file: PathBuf::from("code/device_secret.json"),
        port: WIFI_STREAM_PORT,
        baud: USB_BAUD,
        rest_s: 3.0,
        flex_s: 3.0,
        decision: DecisionConfig::default(),
        speed: 30,
        cooldown_s: 1.0,
        map: Vec::new(),
        dry_run: false,
        verbose: false,
    };
    fn num<T: std::str::FromStr + Into<f64> + Copy>(flag: &str, v: Option<String>, lo: f64, hi: f64) -> Result<T, String> {
        let v = v.ok_or(format!("{flag} needs a value"))?;
        let n: T = v.parse().map_err(|_| format!("{flag}: '{v}' is not a number"))?;
        let f: f64 = n.into();
        if !(lo..=hi).contains(&f) {
            return Err(format!("{flag} must be between {lo} and {hi}"));
        }
        Ok(n)
    }
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "--model" => model = it.next().map(PathBuf::from),
            "--wifi" => {
                let ip = it.next().ok_or("--wifi needs the device IP")?;
                source = Some(Source::Wifi(ip.parse().map_err(|_| format!("--wifi: '{ip}' is not an IP address"))?));
            }
            "--usb" => source = Some(Source::Usb(it.next().ok_or("--usb needs a port")?)),
            "--listen" => source = Some(Source::Listen),
            "--key" => a.key = Some(it.next().ok_or("--key needs a value")?),
            "--secret-file" => a.secret_file = PathBuf::from(it.next().ok_or("--secret-file needs a path")?),
            "--port" => a.port = num::<u16>("--port", it.next(), 1.0, 65535.0)?,
            "--baud" => a.baud = num::<u32>("--baud", it.next(), 0.0, 10_000_000.0)?,
            "--rest-sec" => a.rest_s = num::<f64>("--rest-sec", it.next(), 3.0, 10.0)?,
            "--flex-sec" => a.flex_s = num::<f64>("--flex-sec", it.next(), 3.0, 10.0)?,
            "--confidence" => a.decision.min_confidence = num::<f64>("--confidence", it.next(), 10.0, 99.9)? / 100.0,
            "--margin" => a.decision.min_margin = num::<f64>("--margin", it.next(), 0.0, 50.0)? / 100.0,
            "--debounce" => a.decision.consecutive_required = num::<u32>("--debounce", it.next(), 1.0, 10.0)? as usize,
            "--refractory" => a.decision.refractory_s = num::<f64>("--refractory", it.next(), 0.1, 5.0)?,
            "--speed" => a.speed = num::<i32>("--speed", it.next(), 1.0, 150.0)?,
            "--cooldown" => a.cooldown_s = num::<f64>("--cooldown", it.next(), 0.1, 5.0)?,
            "--map" => {
                let m = it.next().ok_or("--map needs CLASS=ACTION")?;
                let (c, act) = m.split_once('=').ok_or("--map needs CLASS=ACTION")?;
                let act = MOUSE_ACTIONS
                    .iter()
                    .find(|x| x.eq_ignore_ascii_case(act.trim()))
                    .ok_or(format!("--map: unknown action '{act}'"))?;
                a.map.push((c.trim().to_string(), act.to_string()));
            }
            "--dry-run" => a.dry_run = true,
            "--verbose" => a.verbose = true,
            other => return Err(format!("unknown option '{other}' (see --help)")),
        }
    }
    a.model = model.ok_or("--model is required (see --help)")?;
    a.source = source.ok_or("choose a source: --wifi IP, --usb PORT or --listen (see --help)")?;
    // The Python app's confidence spin box starts at 65 %, the engine default.
    Ok(a)
}

/// The automatic gesture -> action mapping of MouseControllerApp.load_model.
fn default_action(class: &str) -> &'static str {
    let c = class.to_lowercase();
    if c.contains("up") {
        "Move Up"
    } else if c.contains("down") {
        "Move Down"
    } else if c.contains("left") && !c.contains("click") {
        "Move Left"
    } else if c.contains("right") && !c.contains("click") {
        "Move Right"
    } else if c.contains("double") {
        "Double Click"
    } else if c.contains("right") && c.contains("click") {
        "Right Click"
    } else if c.contains("click") || c.contains("fist") {
        "Left Click"
    } else {
        "Ignore"
    }
}

fn load_key(a: &Args) -> Result<String, String> {
    let key = match &a.key {
        Some(k) => k.clone(),
        None => {
            let text = std::fs::read_to_string(&a.secret_file)
                .map_err(|e| format!("No device access key: pass --key or create {} ({e})", a.secret_file.display()))?;
            let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", a.secret_file.display()))?;
            v.get("device_access_key").and_then(|k| k.as_str()).unwrap_or("").trim().to_string()
        }
    };
    if key.is_empty() {
        return Err("No device access key is set.".into());
    }
    if key == PLACEHOLDER_KEY {
        return Err("The device access key is still the placeholder. Set a real key in secrets.h (firmware) and code/device_secret.json.".into());
    }
    Ok(key)
}

// ---------------------------------------------------------------------------------------------
// Cursor output
// ---------------------------------------------------------------------------------------------

struct Cursor {
    enigo: Option<enigo::Enigo>,
    last_click: f64,
}

impl Cursor {
    fn new(dry_run: bool) -> Result<Self, String> {
        let enigo = if dry_run {
            None
        } else {
            Some(enigo::Enigo::new(&enigo::Settings::default()).map_err(|e| {
                format!("cannot control the mouse: {e}. On macOS allow this terminal under System Settings > Privacy & Security > Accessibility.")
            })?)
        };
        Ok(Cursor { enigo, last_click: f64::NEG_INFINITY })
    }

    /// pyautogui's fail-safe: a cursor in any screen corner aborts control.
    fn in_corner(&self) -> bool {
        use enigo::Mouse;
        let Some(e) = self.enigo.as_ref() else { return false };
        match (e.location(), e.main_display()) {
            (Ok((x, y)), Ok((w, h))) => (x <= 0 || x >= w - 1) && (y <= 0 || y >= h - 1),
            _ => false,
        }
    }

    /// MouseControllerApp.execute_mouse_action. Err = fail-safe triggered.
    fn execute(&mut self, action: &str, speed: i32, cooldown: f64, now: f64) -> Result<(), String> {
        use enigo::{Button, Coordinate, Direction, Mouse};
        if action == "Ignore" {
            return Ok(());
        }
        if self.in_corner() {
            return Err("Mouse hit the screen corner. Control disabled for safety.".into());
        }
        let (dx, dy) = match action {
            "Move Up" => (0, -speed),
            "Move Down" => (0, speed),
            "Move Left" => (-speed, 0),
            "Move Right" => (speed, 0),
            _ => (0, 0),
        };
        if action.starts_with("Move") {
            match self.enigo.as_mut() {
                Some(e) => e.move_mouse(dx, dy, Coordinate::Rel).map_err(|e| e.to_string())?,
                None => println!("  [dry-run] {action} ({dx:+}, {dy:+}) px"),
            }
        } else if action.contains("Click") && now - self.last_click > cooldown {
            let (button, n) = match action {
                "Right Click" => (Button::Right, 1),
                "Double Click" => (Button::Left, 2),
                _ => (Button::Left, 1),
            };
            match self.enigo.as_mut() {
                Some(e) => {
                    for _ in 0..n {
                        e.button(button, Direction::Click).map_err(|e| e.to_string())?;
                    }
                }
                None => println!("  [dry-run] {action}"),
            }
            self.last_click = now;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Idle,
    Rest(f64),
    Flex(f64),
    Live,
}

#[derive(Default)]
struct Latency {
    samples_us: Vec<f64>,
}

impl Latency {
    fn summary(&mut self) -> Option<String> {
        if self.samples_us.is_empty() {
            return None;
        }
        self.samples_us.sort_by(|a, b| a.total_cmp(b));
        let n = self.samples_us.len();
        let pct = |p: f64| self.samples_us[((n - 1) as f64 * p).round() as usize];
        Some(format!("{n} windows: median {:.1} µs, p95 {:.1} µs, max {:.1} µs (window -> features -> model -> decision)", pct(0.5), pct(0.95), self.samples_us[n - 1]))
    }
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> Result<(), String> {
    let mut clf = Classifier::load(&args.model)?;
    let meta = clf.meta().clone();
    let model_ch = clf.model_channels;
    // check_ready_state: a feature model must use every acquired channel (8 EMG + 3 IMU).
    // Raw-window models (ONNX) take the first `input_channels` columns, EMG first.
    let window_model = meta.input_kind == "window";
    if (!window_model && model_ch != TOTAL_CHANNELS) || model_ch > TOTAL_CHANNELS || model_ch == 0 {
        return Err(format!(
            "model was trained on {model_ch} channels but the armband stream has {TOTAL_CHANNELS} (8 EMG + roll/pitch/yaw)"
        ));
    }
    if (meta.sample_rate - 500.0).abs() > 1e-9 {
        eprintln!("warning: model sample rate {} Hz differs from the 500 Hz stream", meta.sample_rate);
    }
    let prep = pipeline::Preprocessing::from_version(&meta.preprocessing_version);
    let mut actions: HashMap<String, String> =
        meta.class_names.iter().map(|c| (c.clone(), default_action(c).to_string())).collect();
    for (c, act) in &args.map {
        if !actions.contains_key(c) {
            return Err(format!("--map: the model has no class '{c}' (classes: {})", meta.class_names.join(", ")));
        }
        actions.insert(c.clone(), act.clone());
    }

    println!("Model: {} ({}, {} classes, window {} / stride {}, {} preprocessing, {})",
        meta.model_name, meta.model_type, meta.class_names.len(), meta.window_samples, meta.stride_samples,
        prep.describe(), clf.backend());
    for c in &meta.class_names {
        println!("  {c:>16} -> {}", actions[c]);
    }

    let mut cursor = Cursor::new(args.dry_run)?;
    let t0 = Instant::now();
    let now = move || t0.elapsed().as_secs_f64();

    // Ctrl+C -> clean STOP.
    let quit = Arc::new(AtomicBool::new(false));
    {
        let q = quit.clone();
        ctrlc::set_handler(move || q.store(true, Ordering::SeqCst)).map_err(|e| e.to_string())?;
    }
    // Console commands.
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut line = String::new();
        while std::io::stdin().read_line(&mut line).map(|n| n > 0).unwrap_or(false) {
            if tx.send(line.trim().to_lowercase()).is_err() {
                break;
            }
            line.clear();
        }
    });

    // Transport.
    let cfg = IngestConfig::default();
    let mut wifi: Option<(IpAddr, String)> = None;
    let mut ingest = match &args.source {
        Source::Usb(port) => {
            println!("Opening USB {port} at {} baud…", args.baud);
            Ingest::usb_serial(port, args.baud, now(), cfg, KEEPALIVE.as_secs_f64()).map_err(|e| format!("{port}: {e}"))?
        }
        Source::Wifi(_) | Source::Listen => {
            let ing = Ingest::udp(&format!("0.0.0.0:{}", args.port), 4 * 1024 * 1024, now(), cfg)
                .map_err(|e| format!("cannot listen on UDP port {}: {e}", args.port))?;
            if let Source::Wifi(ip) = args.source {
                let key = load_key(&args)?;
                let me = control::local_ip_for(ip)?;
                println!("Starting the stream from {ip} to {me}:{}…", args.port);
                control::start_stream(ip, &key, me, args.port)?;
                wifi = Some((ip, key));
            } else {
                println!("Listening on UDP port {}…", args.port);
            }
            ing
        }
    };
    let keepalive_stop = Arc::new(AtomicBool::new(false));
    let keepalive = wifi.clone().map(|(ip, key)| {
        let stop = keepalive_stop.clone();
        std::thread::spawn(move || {
            let mut next = Instant::now() + KEEPALIVE;
            while !stop.load(Ordering::SeqCst) {
                if Instant::now() >= next {
                    if let Err(e) = control::ping(ip, &key) {
                        eprintln!("keepalive PING failed: {e}");
                    }
                    next = Instant::now() + KEEPALIVE;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        })
    });

    let mut pipe = Pipeline::new(PipelineConfig {
        total_channels: TOTAL_CHANNELS,
        emg_channels: EMG_CHANNELS,
        sample_rate: 500.0,
        window: meta.window_samples,
        stride: meta.stride_samples,
        model_channels: model_ch,
        preprocessing: prep,
    });
    let mut engine = DecisionEngine::new(args.decision);
    let mut phase = Phase::Idle;
    let mut control_on = false;
    let (mut rest, mut flex) = (Vec::<f32>::new(), Vec::<f32>::new());
    let mut events = Vec::new();
    let mut latency = Latency::default();
    let mut last_status = 0.0;
    let mut got_data = false;
    let mut last_label = String::new();
    let mut result: Result<(), String> = Ok(());
    println!("Type c + Enter to calibrate (REST {:.0} s, then FLEX {:.0} s). q + Enter or Ctrl+C quits.", args.rest_s, args.flex_s);

    'main: while !quit.load(Ordering::SeqCst) {
        while let Ok(cmd) = rx.try_recv() {
            match cmd.as_str() {
                "q" | "quit" | "exit" => break 'main,
                "c" | "cal" | "calibrate" => {
                    control_on = false;
                    rest.clear();
                    flex.clear();
                    phase = Phase::Rest(now() + args.rest_s);
                    println!("REST: keep your arm fully relaxed. Do not move. ({:.0} s)", args.rest_s);
                }
                "" if phase == Phase::Live => {
                    control_on = !control_on;
                    println!("Mouse control {}", if control_on { "ON (Enter turns it off)" } else { "OFF" });
                }
                "" => println!("Calibrate first: type c + Enter."),
                other => println!("Unknown command '{other}'. c = calibrate, Enter = toggle control, q = quit."),
            }
        }
        match phase {
            Phase::Rest(end) if now() >= end => {
                phase = Phase::Flex(now() + args.flex_s);
                println!("FLEX: flex the target muscle steadily until this phase ends. ({:.0} s)", args.flex_s);
            }
            Phase::Flex(end) if now() >= end => match pipe.calibrate(&rest, &flex) {
                Ok(r) => {
                    engine = DecisionEngine::new(args.decision);
                    phase = Phase::Live;
                    let q: Vec<String> = r.profile.quality.iter().enumerate().map(|(i, q)| format!("CH{} {q}", i + 1)).collect();
                    println!("Calibration complete. Baseline (ADC): {:?}", r.baseline_offsets.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>());
                    println!("Channel quality: {}", q.join(", "));
                    println!("Live inference running. Press Enter to turn mouse control ON{}.", if args.dry_run { " (dry run)" } else { "" });
                }
                Err(e) => {
                    phase = Phase::Idle;
                    println!("Calibration rejected: {e}. Type c + Enter to retry.");
                }
            },
            _ => {}
        }

        for item in ingest.poll(Duration::from_millis(20)) {
            let p = match item {
                Item::Payload(p) => p,
                Item::Raw { .. } => continue,
                Item::Error(e) => {
                    result = Err(format!("stream failed: {e}"));
                    break 'main;
                }
            };
            if p.empty || p.rows() == 0 {
                continue;
            }
            if !got_data {
                got_data = true;
                println!("Receiving data ({}).", p.source);
            }
            let c = TOTAL_CHANNELS;
            let mut disc = p.restart || ((p.packet_gap > 0 || p.gap_frames > 0) && p.valid.iter().all(|&v| v == 1));
            let mut start = None;
            for r in 0..=p.rows() {
                let ok = r < p.rows() && p.valid[r] == 1;
                match (ok, start) {
                    (true, None) => start = Some(r),
                    (false, Some(s)) => {
                        let rows = &p.batch[s * c..r * c];
                        match phase {
                            Phase::Rest(_) => rest.extend_from_slice(rows),
                            Phase::Flex(_) => flex.extend_from_slice(rows),
                            _ => {
                                let t = now();
                                if let Err(e) = pipe.push(rows, disc, p.packet_gap, t, &mut events) {
                                    eprintln!("preprocessing error: {e}");
                                }
                            }
                        }
                        disc = false;
                        start = None;
                    }
                    // Gap rows (Valid=0) precede the next run.
                    (false, None) if r < p.rows() => disc = true,
                    _ => {}
                }
            }

            for ev in events.drain(..) {
                match ev {
                    WindowEvent::Blocked(q, why) => {
                        if control_on {
                            println!("Mouse control OFF: {why} ({}).", if q.reason.is_empty() { &q.state } else { &q.reason });
                        }
                        control_on = false;
                    }
                    WindowEvent::Ready(win, _q) => {
                        let started = Instant::now();
                        let pred = match clf.classify(&win, meta.window_samples) {
                            Ok(p) => p,
                            Err(e) => {
                                eprintln!("inference error: {e}");
                                continue;
                            }
                        };
                        let d = engine.update(Some(&pred.label), pred.confidence, pred.margin, true);
                        latency.samples_us.push(started.elapsed().as_secs_f64() * 1e6);
                        if args.verbose || (d.action_allowed && pred.label != last_label) {
                            println!("{:>16}  conf {}  margin {}  -> {}",
                                pred.label.to_uppercase(),
                                pred.confidence.map_or("n/a".into(), |c| format!("{:5.1}%", c * 100.0)),
                                pred.margin.map_or("n/a".into(), |m| format!("{m:.2}")),
                                d.state);
                        }
                        last_label = if d.action_allowed { pred.label.clone() } else { String::new() };
                        let action = actions.get(&pred.label).map(String::as_str).unwrap_or("Ignore");
                        if !d.action_allowed || action == "Ignore" || !control_on {
                            continue;
                        }
                        let t = now();
                        if action.contains("Click") && !engine.trigger_click_once(t) {
                            continue;
                        }
                        if let Err(e) = cursor.execute(action, args.speed, args.cooldown_s, t) {
                            control_on = false;
                            println!("{e}");
                        }
                    }
                }
            }
        }

        if now() - last_status >= 10.0 {
            last_status = now();
            let st = ingest.stats();
            let a = &st.assembler;
            let total = a.packets_received + a.packets_missing;
            if total > 0 {
                println!("[link] {} packets, loss {:.2}%, jitter {:.1} ms, restarts {}", a.packets_received,
                    100.0 * a.packets_missing as f64 / total as f64, st.jitter_ms(), a.device_restarts);
            } else if !got_data {
                println!("[link] waiting for data…");
            }
        }
    }

    // Shutdown: control off first, then the stream.
    keepalive_stop.store(true, Ordering::SeqCst);
    if let Some(h) = keepalive {
        let _ = h.join();
    }
    if let Some((ip, key)) = &wifi
        && let Err(e) = control::stop_stream(*ip, key)
    {
        eprintln!("STOP failed: {e}");
    }
    ingest.stop();
    if let Some(s) = latency.summary() {
        println!("Latency: {s}");
    }
    println!("Stopped.");
    result
}

#[cfg(test)]
mod tests {
    use super::default_action;

    #[test]
    fn automatic_mapping_matches_python() {
        let cases = [
            ("UP", "Move Up"), ("wrist_down", "Move Down"), ("LEFT", "Move Left"), ("Right", "Move Right"),
            ("DOUBLE_CLICK", "Double Click"), ("RIGHT_CLICK", "Right Click"), ("LEFT_CLICK", "Left Click"),
            ("fist", "Left Click"), ("REST", "Ignore"), ("pinch", "Ignore"),
        ];
        for (c, a) in cases {
            assert_eq!(default_action(c), a, "{c}");
        }
    }
}
