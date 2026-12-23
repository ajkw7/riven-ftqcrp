//! Riven desktop dashboard (Iced).
//!
//! The seven tabs of the PySide6 app this replaces — Repetition Code, Surface
//! Code Lab, Bloch Sphere, Hardware Profiles, Benchmark Dashboard, Circuit
//! Editor (originally a read-only diagram) and Report / History — backed by the Python experiment package and
//! its native C++/Rust cores through `riven gui-bridge` (see `bridge.rs`).

// Release builds are GUI-subsystem apps on Windows (no console window).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod bridge;
mod plots;
mod win11;

use std::collections::{BTreeSet, HashSet};

use iced::widget::{
    Column, button, canvas, checkbox, column, container, pick_list, row, rule, scrollable, slider,
    text, text_input,
};
use iced::{Element, Fill, Font, Length, Task};
use serde::Deserialize;
use serde_json::{Value, json};

use bridge::Bridge;
use plots::{
    BarChart, Bloch, CircuitClick, CircuitDiagram, CircuitView, Connectivity, LatticeGeometry,
    LatticeView, LogPlot, Series, SeriesStyle, TraceStep,
};

const DEFAULT_CODES: [&str; 5] = ["bit_flip", "phase_flip", "shor9", "steane7", "surface"];
const DEFAULT_DECODERS: [&str; 3] = ["mwpm", "union_find", "belief_propagation"];
const DEFAULT_PRESETS: [&str; 5] = [
    "superconducting_transmon",
    "trapped_ion",
    "neutral_atom",
    "spin_qubit",
    "photonic",
];
const BLOCH_GATES: [&str; 8] = ["H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg"];
/// Circuit-editor tools: label, instruction name, and how many qubits it takes.
const CIRCUIT_TOOLS: [(&str, &str, usize); 13] = [
    ("H", "h", 1),
    ("X", "x", 1),
    ("Y", "y", 1),
    ("Z", "z", 1),
    ("S", "s", 1),
    ("S†", "sdg", 1),
    ("T", "t", 1),
    ("T†", "tdg", 1),
    ("CNOT", "cnot", 2),
    ("CZ", "cz", 2),
    ("SWAP", "swap", 2),
    ("Measure", "measure", 1),
    ("Reset", "reset", 1),
];
/// Playback limit of the bridge (`MAX_TRACE_QUBITS`).
const MAX_CIRCUIT_QUBITS: usize = 32;
const PLAYBACK_TICK: std::time::Duration = std::time::Duration::from_millis(33);
const ALL_CODES: &str = "(all codes)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Repetition,
    Surface,
    Bloch,
    Hardware,
    Benchmark,
    Circuit,
    History,
}

const TABS: [(Tab, &str); 7] = [
    (Tab::Repetition, "Repetition Code"),
    (Tab::Surface, "Surface Code Lab"),
    (Tab::Bloch, "Bloch Sphere"),
    (Tab::Hardware, "Hardware Profiles"),
    (Tab::Benchmark, "Benchmark Dashboard"),
    (Tab::Circuit, "Circuit Editor"),
    (Tab::History, "Report / History"),
];

/// Which request a bridge response belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Job {
    Choices,
    RepetitionSweep,
    SurfaceLattice,
    SurfaceTrial,
    Bloch,
    HardwareProfile,
    NoiseSweep,
    Benchmark,
    Circuit,
    CircuitTrace,
    History,
    HistoryExport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportFormat {
    Csv,
    Json,
}

#[derive(Debug, Clone)]
enum Field {
    RepPMin,
    RepPMax,
    RepSteps,
    RepTrials,
    RepSeed,
    SurfDistance,
    SurfP,
    SurfSeed,
    SurfRounds,
    HwSize,
    NoiseLeakage,
    NoiseCoherent,
    NoiseCrosstalk,
    NoiseCosmic,
    NoiseDistance,
    NoiseTrials,
    NoiseSeed,
    BenchP,
    BenchTrials,
    BenchDistance,
    BenchSeed,
    CircDistance,
    CircSeed,
    HistLimit,
}

#[derive(Debug, Clone)]
enum Pick {
    SurfDecoder(String),
    HwPreset(String),
    NoiseCode(String),
    NoiseDecoder(String),
    BenchDecoder(String),
    CircCode(String),
    CircDecoder(String),
    HistCode(String),
}

#[derive(Debug, Clone)]
enum Message {
    Tab(Tab),
    Field(Field, String),
    Pick(Pick),
    Run(Job),
    Done(Job, Result<Value, String>),
    SurfaceRound(u32),
    SurfaceMultiround,
    BlochGate(&'static str),
    BlochReset,
    BlochElevation(f32),
    BlochAzimuth(f32),
    NoiseIdle(bool),
    NoiseXBasis(bool),
    BenchCode(String, bool),
    Export(ExportFormat),
    ExportTo(ExportFormat, Option<std::path::PathBuf>),
    Circuit(CircuitMessage),
}

#[derive(Debug, Clone, Copy)]
enum CircuitMessage {
    /// Index into `CIRCUIT_TOOLS`, or `None` to erase.
    Tool(Option<usize>),
    Click(CircuitClick),
    AddQubit,
    RemoveQubit,
    Blank,
    Undo,
    Play,
    Seek(f32),
    /// Whole instructions, forward or back.
    Step(i32),
    Speed(f32),
    Tick,
}

#[derive(Debug, Clone, Deserialize)]
struct ThresholdPoint {
    physical_error_rate: f64,
    logical_error_rate: f64,
    #[serde(default)]
    analytic_logical_error_rate: Option<f64>,
    #[serde(default)]
    ci_low: Option<f64>,
    #[serde(default)]
    ci_high: Option<f64>,
}

/// A 95% interval as `[low, high]`.
fn interval(low: Option<f64>, high: Option<f64>) -> String {
    match (low, high) {
        (Some(low), Some(high)) => format!("[{low:.5}, {high:.5}]"),
        _ => "n/a".into(),
    }
}

/// The strings in the list `value[key]`, each with `prefix` in front.
fn remarks(value: &Value, key: &str, prefix: &str) -> Vec<String> {
    value[key]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|w| w.as_str())
        .map(|w| format!("{prefix}: {w}"))
        .collect()
}

#[derive(Debug, Clone, Deserialize)]
struct SurfaceTrial {
    #[serde(default)]
    decoder_used: Option<String>,
    lattice: LatticeGeometry,
    rounds: u32,
    logical_bit_in: i64,
    logical_bit_out: i64,
    logical_error: bool,
    num_x_defects: i64,
    num_z_defects: i64,
    num_measurement_blips: Option<i64>,
    x_defect_history: Vec<Vec<i64>>,
    z_defect_history: Vec<Vec<i64>>,
    x_matched_pairs: Vec<(i64, Option<i64>)>,
    z_matched_pairs: Vec<(i64, Option<i64>)>,
}

#[derive(Debug, Clone, Deserialize)]
struct BlochState {
    alpha: [f64; 2],
    beta: [f64; 2],
    vector: [f64; 3],
    theta_deg: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct DeviceSummary {
    name: String,
    num_qubits: usize,
    t1_us: f64,
    t2_us: f64,
    frequency_ghz: f64,
    measurement_fidelity: f64,
    reset_fidelity: f64,
    temperature_mk: f64,
    pulse_timing_jitter_ns: f64,
    native_gate_set: Vec<String>,
    connectivity: Vec<(usize, usize)>,
    gate_durations_ns: std::collections::HashMap<String, f64>,
    gate_fidelities: std::collections::HashMap<String, f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct BenchmarkRow {
    label: String,
    runtime_seconds: f64,
    peak_memory_bytes: f64,
    logical_error_rate: Option<f64>,
    #[serde(default)]
    ci_low: Option<f64>,
    #[serde(default)]
    ci_high: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct HistoryRow {
    recorded_at: String,
    code: String,
    physical_error_rate: f64,
    trials: i64,
    logical_failures: i64,
    logical_error_rate: f64,
    #[serde(default)]
    ci_low: Option<f64>,
    #[serde(default)]
    ci_high: Option<f64>,
    #[serde(default)]
    union_find_trials: Option<i64>,
}

impl HistoryRow {
    /// The code label, which names the decoder, and how often union-find ran
    /// instead of it.
    fn code_and_decoder(&self) -> String {
        match self.union_find_trials {
            Some(n) if n > 0 => format!("{} (union-find in {n} trials)", self.code),
            _ => self.code.clone(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct HistoryResult {
    db_path: String,
    codes: Vec<String>,
    rows: Vec<HistoryRow>,
}

fn parse<T: std::str::FromStr>(value: &str, name: &str) -> Result<T, String> {
    value
        .trim()
        .parse()
        .map_err(|_| format!("{name}: '{value}' is not a valid number"))
}

fn parse_in<T: std::str::FromStr + PartialOrd + std::fmt::Display>(
    value: &str,
    name: &str,
    lo: T,
    hi: T,
) -> Result<T, String> {
    let v: T = parse(value, name)?;
    if !(v >= lo && v <= hi) {
        Err(format!("{name} must be between {lo} and {hi}"))
    } else {
        Ok(v)
    }
}

struct App {
    bridge: Bridge,
    tab: Tab,
    busy: HashSet<Job>,
    status: String,
    codes: Vec<String>,
    decoders: Vec<String>,
    presets: Vec<String>,

    rep_p_min: String,
    rep_p_max: String,
    rep_steps: String,
    rep_trials: String,
    rep_seed: String,
    rep_log: String,
    rep_plot: LogPlot,

    surf_distance: String,
    surf_p: String,
    surf_decoder: String,
    surf_seed: String,
    surf_rounds: String,
    surf_lattice: Option<LatticeGeometry>,
    surf_trial: Option<SurfaceTrial>,
    surf_round: u32,
    surf_log: String,

    bloch_gates: Vec<&'static str>,
    bloch_state: Option<BlochState>,
    bloch_elevation: f32,
    bloch_azimuth: f32,
    bloch_error: Option<String>,

    hw_preset: String,
    hw_size: String,
    hw_summary: String,
    hw_graph: Connectivity,
    noise_idle: bool,
    noise_x_basis: bool,
    noise_leakage: String,
    noise_coherent: String,
    noise_crosstalk: String,
    noise_cosmic: String,
    noise_code: String,
    noise_decoder: String,
    noise_distance: String,
    noise_trials: String,
    noise_seed: String,
    noise_log: String,

    bench_codes: BTreeSet<String>,
    bench_p: String,
    bench_trials: String,
    bench_distance: String,
    bench_decoder: String,
    bench_seed: String,
    bench_log: String,
    bench_rates: BarChart,
    bench_runtimes: BarChart,

    circ_code: String,
    circ_distance: String,
    circ_decoder: String,
    circ_diagram: Option<CircuitDiagram>,
    circ_info: String,
    circ_tool: Option<usize>,
    circ_pending: Option<usize>,
    circ_undo: Vec<CircuitDiagram>,
    circ_seed: String,
    /// Playback frames; empty until the current circuit has been simulated.
    circ_steps: Vec<TraceStep>,
    circ_position: f32,
    circ_playing: bool,
    /// Instructions per second.
    circ_speed: f32,
    /// Bumped on every edit, so a late simulation of an older circuit is dropped.
    circ_revision: u64,
    circ_trace_revision: u64,

    hist_code: String,
    hist_codes: Vec<String>,
    hist_limit: String,
    hist_rows: Vec<HistoryRow>,
    hist_status: String,
}

impl App {
    fn new() -> (Self, Task<Message>) {
        let owned = |list: &[&str]| list.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let app = Self {
            bridge: Bridge::default(),
            tab: Tab::Repetition,
            busy: HashSet::new(),
            status: "Starting the Riven bridge…".into(),
            codes: owned(&DEFAULT_CODES),
            decoders: owned(&DEFAULT_DECODERS),
            presets: owned(&DEFAULT_PRESETS),
            rep_p_min: "0.01".into(),
            rep_p_max: "0.4".into(),
            rep_steps: "8".into(),
            rep_trials: "20000".into(),
            rep_seed: "1234".into(),
            rep_log: String::new(),
            rep_plot: LogPlot::default(),
            surf_distance: "3".into(),
            surf_p: "0.02".into(),
            surf_decoder: DEFAULT_DECODERS[0].into(),
            surf_seed: "1".into(),
            surf_rounds: "1".into(),
            surf_lattice: None,
            surf_trial: None,
            surf_round: 0,
            surf_log: String::new(),
            bloch_gates: Vec::new(),
            bloch_state: None,
            bloch_elevation: 30.0,
            bloch_azimuth: -60.0,
            bloch_error: None,
            hw_preset: DEFAULT_PRESETS[0].into(),
            hw_size: "4".into(),
            hw_summary: String::new(),
            hw_graph: Connectivity::default(),
            noise_idle: false,
            noise_x_basis: false,
            noise_leakage: "0".into(),
            noise_coherent: "0".into(),
            noise_crosstalk: "0".into(),
            noise_cosmic: "0".into(),
            noise_code: DEFAULT_CODES[0].into(),
            noise_decoder: DEFAULT_DECODERS[0].into(),
            noise_distance: "3".into(),
            noise_trials: "2000".into(),
            noise_seed: "7".into(),
            noise_log: String::new(),
            bench_codes: DEFAULT_CODES.iter().map(|c| (*c).to_string()).collect(),
            bench_p: "0.02".into(),
            bench_trials: "2000".into(),
            bench_distance: "3".into(),
            bench_decoder: DEFAULT_DECODERS[0].into(),
            bench_seed: "10".into(),
            bench_log: String::new(),
            bench_rates: BarChart {
                y_label: "logical error rate".into(),
                color: Some(plots::RED),
                ..BarChart::default()
            },
            bench_runtimes: BarChart {
                y_label: "runtime (s)".into(),
                color: Some(plots::BLUE),
                ..BarChart::default()
            },
            circ_code: DEFAULT_CODES[0].into(),
            circ_distance: "3".into(),
            circ_decoder: DEFAULT_DECODERS[0].into(),
            circ_diagram: None,
            circ_info: "-".into(),
            circ_tool: Some(0),
            circ_pending: None,
            circ_undo: Vec::new(),
            circ_seed: "1".into(),
            circ_steps: Vec::new(),
            circ_position: 0.0,
            circ_playing: false,
            circ_speed: 2.0,
            circ_revision: 0,
            circ_trace_revision: 0,
            hist_code: ALL_CODES.into(),
            hist_codes: Vec::new(),
            hist_limit: "200".into(),
            hist_rows: Vec::new(),
            hist_status: "-".into(),
        };
        // Same start-up work the PySide6 tabs did in their constructors.
        let mut app = app;
        let tasks = [
            Job::Choices,
            Job::SurfaceLattice,
            Job::Bloch,
            Job::HardwareProfile,
            Job::Circuit,
            Job::History,
        ]
        .map(|job| app.start(job));
        (app, Task::batch(tasks))
    }

    fn call(&self, job: Job, op: &'static str, args: Value) -> Task<Message> {
        let bridge = self.bridge.clone();
        Task::perform(
            async move {
                std::thread::spawn(move || bridge.call(op, args))
                    .join()
                    .unwrap_or_else(|_| Err("bridge worker panicked".into()))
            },
            move |result| Message::Done(job, result),
        )
    }

    /// Validates the inputs for `job` and starts the bridge request.
    fn start(&mut self, job: Job) -> Task<Message> {
        if self.busy.contains(&job) {
            return Task::none();
        }
        let request = match self.request(job) {
            Ok(request) => request,
            Err(error) => {
                self.report(job, Err(error));
                return Task::none();
            }
        };
        self.busy.insert(job);
        let (op, args) = request;
        self.call(job, op, args)
    }

    fn request(&self, job: Job) -> Result<(&'static str, Value), String> {
        Ok(match job {
            Job::Choices => ("choices", json!({})),
            Job::RepetitionSweep => {
                let p_min: f64 = parse_in(&self.rep_p_min, "physical p min", 0.0001, 1.0)?;
                let p_max: f64 = parse_in(&self.rep_p_max, "physical p max", 0.0001, 1.0)?;
                if p_min >= p_max {
                    return Err("physical p min must be strictly less than physical p max.".into());
                }
                (
                    "repetition_sweep",
                    json!({
                        "p_min": p_min, "p_max": p_max,
                        "steps": parse_in::<u32>(&self.rep_steps, "sweep points", 2, 50)?,
                        "trials": parse_in::<u32>(&self.rep_trials, "trials per point", 100, 1_000_000)?,
                        "seed": parse_in::<u64>(&self.rep_seed, "random seed", 0, 2_000_000_000)?,
                    }),
                )
            }
            Job::SurfaceLattice => (
                "surface_lattice",
                json!({"distance": parse_in::<u32>(&self.surf_distance, "distance", 2, 9)?}),
            ),
            Job::SurfaceTrial => self.surface_trial_request(false)?,
            Job::Bloch => ("bloch", json!({"gates": self.bloch_gates})),
            Job::HardwareProfile => (
                "hardware_profile",
                json!({"preset": self.hw_preset, "size": parse_in::<u32>(&self.hw_size, "size", 2, 12)?}),
            ),
            Job::NoiseSweep => (
                "noise_sweep",
                json!({
                    "preset": self.hw_preset,
                    "idle_decay": self.noise_idle,
                    "basis": if self.noise_x_basis { "x" } else { "z" },
                    "leakage": parse_in::<f64>(&self.noise_leakage, "leakage probability", 0.0, 1.0)?,
                    "coherent": parse_in::<f64>(&self.noise_coherent, "coherent over-rotation", 0.0, std::f64::consts::PI)?,
                    "crosstalk": parse_in::<f64>(&self.noise_crosstalk, "crosstalk strength", 0.0, std::f64::consts::PI)?,
                    "cosmic_ray": parse_in::<f64>(&self.noise_cosmic, "cosmic-ray rate", 0.0, 1.0)?,
                    "code": self.noise_code,
                    "decoder": self.noise_decoder,
                    "distance": parse_in::<u32>(&self.noise_distance, "distance", 2, 7)?,
                    "trials": parse_in::<u32>(&self.noise_trials, "trials per point", 100, 1_000_000)?,
                    "seed": parse_in::<u64>(&self.noise_seed, "seed", 0, 2_000_000_000)?,
                }),
            ),
            Job::Benchmark => {
                if self.bench_codes.is_empty() {
                    return Err("Select at least one code.".into());
                }
                // Keep the checkbox order stable (same order as the code list).
                let codes: Vec<&String> = self
                    .codes
                    .iter()
                    .filter(|c| self.bench_codes.contains(*c))
                    .collect();
                (
                    "benchmark",
                    json!({
                        "codes": codes,
                        "p": parse_in::<f64>(&self.bench_p, "physical error rate p", 0.0, 0.5)?,
                        "trials": parse_in::<u32>(&self.bench_trials, "trials", 100, 1_000_000)?,
                        "distance": parse_in::<u32>(&self.bench_distance, "distance", 2, 9)?,
                        "decoder": self.bench_decoder,
                        "seed": parse_in::<u64>(&self.bench_seed, "seed", 0, 2_000_000_000)?,
                    }),
                )
            }
            Job::Circuit => (
                "circuit_diagram",
                json!({
                    "code": self.circ_code,
                    "distance": parse_in::<u32>(&self.circ_distance, "distance", 2, 7)?,
                    "decoder": self.circ_decoder,
                }),
            ),
            Job::CircuitTrace => {
                let diagram = self.circ_diagram.as_ref().ok_or("render a circuit first")?;
                (
                    "circuit_trace",
                    json!({
                        "num_qubits": diagram.num_qubits,
                        "instructions": diagram.instructions,
                        "seed": parse_in::<u64>(&self.circ_seed, "seed", 0, 2_000_000_000)?,
                    }),
                )
            }
            Job::History => ("history", self.history_args()?),
            Job::HistoryExport => return Err("use the export buttons".into()),
        })
    }

    fn surface_trial_request(&self, multiround: bool) -> Result<(&'static str, Value), String> {
        let mut args = json!({
            "distance": parse_in::<u32>(&self.surf_distance, "distance", 2, 9)?,
            "p": parse_in::<f64>(&self.surf_p, "physical error rate p", 0.0, 0.5)?,
            "seed": parse_in::<u64>(&self.surf_seed, "seed", 0, 2_000_000_000)?,
            "decoder": self.surf_decoder,
        });
        if multiround {
            args["rounds"] = json!(parse_in::<u32>(&self.surf_rounds, "rounds", 1, 50)?);
        }
        Ok(("surface_trial", args))
    }

    fn history_args(&self) -> Result<Value, String> {
        let code = (self.hist_code != ALL_CODES).then(|| self.hist_code.clone());
        Ok(
            json!({"code": code, "limit": parse_in::<u32>(&self.hist_limit, "row limit", 1, 10_000)?}),
        )
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Tab(tab) => self.tab = tab,
            Message::Field(field, value) => *self.field_mut(&field) = value,
            Message::Pick(pick) => return self.pick(pick),
            Message::Run(Job::SurfaceTrial) => {
                if self.busy.contains(&Job::SurfaceTrial) {
                    return Task::none();
                }
                return self.run_surface_trial(false);
            }
            Message::Run(job) => return self.start(job),
            Message::Done(job, result) => {
                self.busy.remove(&job);
                self.report(job, result);
            }
            Message::SurfaceRound(round) => self.surf_round = round,
            Message::SurfaceMultiround => {
                if self.busy.contains(&Job::SurfaceTrial) {
                    return Task::none();
                }
                return self.run_surface_trial(true);
            }
            Message::BlochGate(gate) => {
                self.bloch_gates.push(gate);
                return self.start(Job::Bloch);
            }
            Message::BlochReset => {
                self.bloch_gates.clear();
                return self.start(Job::Bloch);
            }
            Message::Circuit(message) => return self.edit_circuit(message),
            Message::BlochElevation(v) => self.bloch_elevation = v,
            Message::BlochAzimuth(v) => self.bloch_azimuth = v,
            Message::NoiseIdle(v) => self.noise_idle = v,
            Message::NoiseXBasis(v) => self.noise_x_basis = v,
            Message::BenchCode(code, on) => {
                if on {
                    self.bench_codes.insert(code);
                } else {
                    self.bench_codes.remove(&code);
                }
            }
            Message::Export(format) => {
                if self.hist_rows.is_empty() {
                    self.hist_status = "Nothing to export; refresh first.".into();
                    return Task::none();
                }
                let (name, ext) = match format {
                    ExportFormat::Csv => ("CSV files", "csv"),
                    ExportFormat::Json => ("JSON files", "json"),
                };
                return Task::perform(
                    async move {
                        rfd::AsyncFileDialog::new()
                            .set_title("Export history")
                            .set_file_name(format!("history_export.{ext}"))
                            .add_filter(name, &[ext])
                            .save_file()
                            .await
                            .map(|handle| handle.path().to_path_buf())
                    },
                    move |path| Message::ExportTo(format, path),
                );
            }
            Message::ExportTo(_, None) => {}
            Message::ExportTo(format, Some(path)) => {
                let mut args = match self.history_args() {
                    Ok(args) => args,
                    Err(error) => {
                        self.hist_status = error;
                        return Task::none();
                    }
                };
                args["path"] = json!(path);
                args["format"] = json!(if format == ExportFormat::Csv {
                    "csv"
                } else {
                    "json"
                });
                self.busy.insert(Job::HistoryExport);
                return self.call(Job::HistoryExport, "history_export", args);
            }
        }
        Task::none()
    }

    fn run_surface_trial(&mut self, multiround: bool) -> Task<Message> {
        match self.surface_trial_request(multiround) {
            Ok((op, args)) => {
                self.busy.insert(Job::SurfaceTrial);
                self.call(Job::SurfaceTrial, op, args)
            }
            Err(error) => {
                self.surf_log = format!("Error:\n{error}");
                Task::none()
            }
        }
    }

    fn pick(&mut self, pick: Pick) -> Task<Message> {
        match pick {
            Pick::SurfDecoder(v) => self.surf_decoder = v,
            Pick::HwPreset(v) => self.hw_preset = v,
            Pick::NoiseCode(v) => self.noise_code = v,
            Pick::NoiseDecoder(v) => self.noise_decoder = v,
            Pick::BenchDecoder(v) => self.bench_decoder = v,
            Pick::CircCode(v) => self.circ_code = v,
            Pick::CircDecoder(v) => self.circ_decoder = v,
            Pick::HistCode(v) => {
                // Changing the filter refreshes immediately, as before.
                self.hist_code = v;
                return self.start(Job::History);
            }
        }
        Task::none()
    }

    fn stop_playback(&mut self) {
        self.circ_steps.clear();
        self.circ_position = 0.0;
        self.circ_playing = false;
        self.circ_revision += 1;
    }

    /// Saves the circuit for undo and discards everything derived from it.
    fn remember_circuit(&mut self) {
        const UNDO_LEVELS: usize = 100;
        if let Some(diagram) = &self.circ_diagram {
            if self.circ_undo.len() == UNDO_LEVELS {
                self.circ_undo.remove(0);
            }
            self.circ_undo.push(diagram.clone());
        }
        self.circ_pending = None;
        self.stop_playback();
    }

    /// Edits the circuit in place, marking it as no longer the original.
    fn change_circuit(&mut self, change: impl FnOnce(&mut CircuitDiagram)) {
        self.remember_circuit();
        if let Some(diagram) = &mut self.circ_diagram {
            change(diagram);
            diagram.code = "edited circuit".into();
            self.circ_info = format!(
                "{} qubits, {} instructions",
                diagram.num_qubits,
                diagram.instructions.len()
            );
        }
    }

    fn click_circuit(&mut self, click: CircuitClick) {
        let Some(tool) = self.circ_tool else {
            if let Some(gate) = click.gate {
                self.change_circuit(|d| {
                    d.instructions.remove(gate);
                });
            }
            return;
        };
        let (label, name, arity) = CIRCUIT_TOOLS[tool];
        let qubits = match (arity, self.circ_pending) {
            (1, _) => vec![click.qubit],
            (_, Some(first)) if first != click.qubit => vec![first, click.qubit],
            (_, Some(_)) => {
                self.circ_pending = None;
                self.circ_info = "-".into();
                return;
            }
            (_, None) => {
                self.circ_pending = Some(click.qubit);
                self.circ_info = format!("{label}: q{} chosen, now click the second qubit", click.qubit);
                return;
            }
        };
        self.change_circuit(|d| d.insert(name, qubits, click.column));
    }

    fn edit_circuit(&mut self, message: CircuitMessage) -> Task<Message> {
        let last = self.circ_steps.len().saturating_sub(1) as f32;
        match message {
            CircuitMessage::Tool(tool) => {
                self.circ_tool = tool;
                self.circ_pending = None;
            }
            CircuitMessage::Click(click) => self.click_circuit(click),
            CircuitMessage::AddQubit => {
                if self.circ_diagram.as_ref().is_some_and(|d| d.num_qubits < MAX_CIRCUIT_QUBITS) {
                    self.change_circuit(CircuitDiagram::add_qubit);
                }
            }
            CircuitMessage::RemoveQubit => {
                if self.circ_diagram.as_ref().is_some_and(|d| d.num_qubits > 1) {
                    self.change_circuit(CircuitDiagram::remove_qubit);
                }
            }
            CircuitMessage::Blank => {
                self.change_circuit(|d| {
                    d.instructions.clear();
                    d.num_qubits = 3;
                });
            }
            CircuitMessage::Undo => {
                if let Some(previous) = self.circ_undo.pop() {
                    self.circ_diagram = Some(previous);
                    self.circ_pending = None;
                    self.stop_playback();
                }
            }
            CircuitMessage::Play => {
                self.circ_playing = !self.circ_playing;
                if self.circ_playing && self.circ_position >= last {
                    self.circ_position = 0.0;
                }
                return self.simulate_circuit();
            }
            CircuitMessage::Seek(position) => {
                self.circ_playing = false;
                self.circ_position = position.min(last);
            }
            CircuitMessage::Step(by) => {
                self.circ_playing = false;
                self.circ_position = (self.circ_position.floor() + by as f32).clamp(0.0, last);
                return self.simulate_circuit();
            }
            CircuitMessage::Speed(speed) => self.circ_speed = speed,
            CircuitMessage::Tick => {
                if self.circ_playing && !self.circ_steps.is_empty() {
                    self.circ_position += self.circ_speed * PLAYBACK_TICK.as_secs_f32();
                    if self.circ_position >= last {
                        self.circ_position = last;
                        self.circ_playing = false;
                    }
                }
            }
        }
        Task::none()
    }

    /// Asks for playback frames unless the current circuit already has them.
    fn simulate_circuit(&mut self) -> Task<Message> {
        if !self.circ_steps.is_empty() || self.busy.contains(&Job::CircuitTrace) {
            return Task::none();
        }
        self.circ_trace_revision = self.circ_revision;
        self.start(Job::CircuitTrace)
    }

    fn subscription(&self) -> iced::Subscription<Message> {
        if self.circ_playing && self.tab == Tab::Circuit {
            iced::time::every(PLAYBACK_TICK).map(|_| Message::Circuit(CircuitMessage::Tick))
        } else {
            iced::Subscription::none()
        }
    }

    fn field_mut(&mut self, field: &Field) -> &mut String {
        match field {
            Field::RepPMin => &mut self.rep_p_min,
            Field::RepPMax => &mut self.rep_p_max,
            Field::RepSteps => &mut self.rep_steps,
            Field::RepTrials => &mut self.rep_trials,
            Field::RepSeed => &mut self.rep_seed,
            Field::SurfDistance => &mut self.surf_distance,
            Field::SurfP => &mut self.surf_p,
            Field::SurfSeed => &mut self.surf_seed,
            Field::SurfRounds => &mut self.surf_rounds,
            Field::HwSize => &mut self.hw_size,
            Field::NoiseLeakage => &mut self.noise_leakage,
            Field::NoiseCoherent => &mut self.noise_coherent,
            Field::NoiseCrosstalk => &mut self.noise_crosstalk,
            Field::NoiseCosmic => &mut self.noise_cosmic,
            Field::NoiseDistance => &mut self.noise_distance,
            Field::NoiseTrials => &mut self.noise_trials,
            Field::NoiseSeed => &mut self.noise_seed,
            Field::BenchP => &mut self.bench_p,
            Field::BenchTrials => &mut self.bench_trials,
            Field::BenchDistance => &mut self.bench_distance,
            Field::BenchSeed => &mut self.bench_seed,
            Field::CircDistance => &mut self.circ_distance,
            Field::CircSeed => {
                // Another seed means other measurement outcomes.
                self.stop_playback();
                &mut self.circ_seed
            }
            Field::HistLimit => &mut self.hist_limit,
        }
    }

    fn report(&mut self, job: Job, result: Result<Value, String>) {
        let value = match result {
            Ok(value) => value,
            Err(error) => {
                let message = format!("Error:\n{error}");
                match job {
                    Job::Choices => self.status = format!("Riven bridge unavailable — {error}"),
                    Job::RepetitionSweep => self.rep_log = message,
                    Job::SurfaceLattice | Job::SurfaceTrial => self.surf_log = message,
                    Job::Bloch => {
                        self.bloch_error = Some(error);
                        self.bloch_gates.pop();
                    }
                    Job::HardwareProfile => self.hw_summary = message,
                    Job::NoiseSweep => self.noise_log = message,
                    Job::Benchmark => self.bench_log = message,
                    Job::Circuit | Job::CircuitTrace => {
                        self.circ_playing = false;
                        self.circ_info = format!("Error: {error}");
                    }
                    Job::History => self.hist_status = format!("Error: {error}"),
                    Job::HistoryExport => self.hist_status = format!("Export failed: {error}"),
                }
                return;
            }
        };
        if let Err(error) = self.apply(job, value) {
            self.report(job, Err(format!("unexpected bridge response: {error}")));
        }
    }

    fn apply(&mut self, job: Job, value: Value) -> Result<(), serde_json::Error> {
        let strings = |v: &Value| -> Vec<String> {
            v.as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default()
        };
        match job {
            Job::Choices => {
                for (target, key) in [
                    (&mut self.codes, "codes"),
                    (&mut self.decoders, "decoders"),
                    (&mut self.presets, "presets"),
                ] {
                    let list = strings(&value[key]);
                    if !list.is_empty() {
                        *target = list;
                    }
                }
                self.status = format!(
                    "Ready | C++: {} | Rust: {}",
                    value["status"]["cpp_core"].as_str().unwrap_or("?"),
                    value["status"]["rust_core"].as_str().unwrap_or("?")
                );
            }
            Job::RepetitionSweep => {
                let points: Vec<ThresholdPoint> = serde_json::from_value(value["points"].clone())?;
                let mut lines = vec![format!(
                    "{:>10}  {:>10}  {:>20}  {:>14}",
                    "p", "p_L (MC)", "95% interval", "p_L (analytic)"
                )];
                lines.extend(points.iter().map(|p| {
                    format!(
                        "{:>10.4}  {:>10.5}  {:>20}  {:>14.5}",
                        p.physical_error_rate,
                        p.logical_error_rate,
                        interval(p.ci_low, p.ci_high),
                        p.analytic_logical_error_rate.unwrap_or(f64::NAN)
                    )
                }));
                self.rep_log = lines.join("\n");
                let ps: Vec<(f64, f64)> = points
                    .iter()
                    .map(|p| (p.physical_error_rate, p.physical_error_rate))
                    .collect();
                self.rep_plot = LogPlot {
                    title: "3-qubit bit-flip repetition code".into(),
                    x_label: "physical error rate p".into(),
                    y_label: "logical error rate".into(),
                    series: vec![
                        Series {
                            label: "break-even".into(),
                            color: iced::Color::from_rgb(0.55, 0.55, 0.55),
                            style: SeriesStyle::Dashed,
                            points: ps,
                            intervals: Vec::new(),
                        },
                        Series {
                            label: "analytic".into(),
                            color: plots::BLUE,
                            style: SeriesStyle::Line,
                            points: points
                                .iter()
                                .filter_map(|p| {
                                    Some((p.physical_error_rate, p.analytic_logical_error_rate?))
                                })
                                .collect(),
                            intervals: Vec::new(),
                        },
                        Series {
                            label: "Monte Carlo (95% interval)".into(),
                            color: plots::ORANGE,
                            style: SeriesStyle::Markers,
                            points: points
                                .iter()
                                .map(|p| (p.physical_error_rate, p.logical_error_rate))
                                .collect(),
                            intervals: points
                                .iter()
                                .filter_map(|p| {
                                    Some((p.physical_error_rate, p.ci_low?, p.ci_high?))
                                })
                                .collect(),
                        },
                    ],
                };
            }
            Job::SurfaceLattice => {
                let lattice: LatticeGeometry = serde_json::from_value(value)?;
                self.surf_log = format!(
                    "Built distance-{} lattice: {} data, {} ancilla qubits.",
                    lattice.distance, lattice.num_data, lattice.num_ancilla
                );
                self.surf_lattice = Some(lattice);
                self.surf_trial = None;
                self.surf_round = 0;
            }
            Job::SurfaceTrial => {
                let trial: SurfaceTrial = serde_json::from_value(value)?;
                let mut lines = vec![if trial.num_measurement_blips.is_some() {
                    format!(
                        "distance = {}, rounds = {}",
                        trial.lattice.distance, trial.rounds
                    )
                } else {
                    format!("distance = {}", trial.lattice.distance)
                }];
                if let Some(decoder) = &trial.decoder_used {
                    lines.push(format!("decoder = {decoder}"));
                }
                lines.push(format!("logical bit in  = {}", trial.logical_bit_in));
                lines.push(format!("logical bit out = {}", trial.logical_bit_out));
                lines.push(format!("logical error   = {}", trial.logical_error));
                if let Some(blips) = trial.num_measurement_blips {
                    lines.push(format!("likely measurement blips = {blips}"));
                    lines.push(format!("final-round X defects = {}", trial.num_x_defects));
                    lines.push(format!("final-round Z defects = {}", trial.num_z_defects));
                    lines.push(String::new());
                    lines.push("drag the slider to scrub through the syndrome timeline.".into());
                } else {
                    lines.push(format!("X defects (this round) = {}", trial.num_x_defects));
                    lines.push(format!("Z defects (this round) = {}", trial.num_z_defects));
                }
                self.surf_log = lines.join("\n");
                self.surf_round = trial.rounds.saturating_sub(1);
                self.surf_lattice = Some(trial.lattice.clone());
                self.surf_trial = Some(trial);
            }
            Job::Bloch => {
                self.bloch_state = Some(serde_json::from_value(value)?);
                self.bloch_error = None;
            }
            Job::HardwareProfile => {
                let s: DeviceSummary = serde_json::from_value(value)?;
                let mut lines = vec![
                    format!("name: {}", s.name),
                    format!("num_qubits: {}", s.num_qubits),
                    format!("T1: {:.4} us   T2: {:.4} us", s.t1_us, s.t2_us),
                    format!("frequency: {:.4} GHz", s.frequency_ghz),
                    format!("measurement fidelity: {:.5}", s.measurement_fidelity),
                    format!("reset fidelity: {:.5}", s.reset_fidelity),
                    format!("temperature: {:.4} mK", s.temperature_mk),
                    format!("pulse timing jitter: {:.4} ns", s.pulse_timing_jitter_ns),
                    String::new(),
                    "native gates / durations (ns) / fidelities:".into(),
                ];
                for gate in &s.native_gate_set {
                    lines.push(format!(
                        "  {gate:>6}: {:>10.4} ns   F={:.5}",
                        s.gate_durations_ns.get(gate).copied().unwrap_or(f64::NAN),
                        s.gate_fidelities.get(gate).copied().unwrap_or(f64::NAN)
                    ));
                }
                self.hw_summary = lines.join("\n");
                self.hw_graph = Connectivity {
                    num_qubits: s.num_qubits,
                    edges: s.connectivity,
                };
            }
            Job::NoiseSweep => {
                let points: Vec<ThresholdPoint> = serde_json::from_value(value["points"].clone())?;
                let mut lines = vec![format!(
                    "{:>10}  {:>16}  {:>20}",
                    "p", "p_L (empirical)", "95% interval"
                )];
                lines.extend(points.iter().map(|p| {
                    format!(
                        "{:>10.4}  {:>16.5}  {:>20}",
                        p.physical_error_rate,
                        p.logical_error_rate,
                        interval(p.ci_low, p.ci_high)
                    )
                }));
                lines.extend(remarks(&value, "notes", "Note"));
                lines.extend(remarks(&value, "warnings", "Warning"));
                self.noise_log = lines.join("\n");
            }
            Job::Benchmark => {
                let rows: Vec<BenchmarkRow> = serde_json::from_value(value["results"].clone())?;
                let mut lines = vec![format!(
                    "{:>20}  {:>10}  {:>20}  {:>12}  {:>14}",
                    "label", "p_L", "95% interval", "runtime (s)", "peak mem (KB)"
                )];
                for r in &rows {
                    let rate = r
                        .logical_error_rate
                        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.5}"));
                    lines.push(format!(
                        "{:>20}  {rate:>10}  {:>20}  {:>12.4}  {:>14.1}",
                        r.label,
                        interval(r.ci_low, r.ci_high),
                        r.runtime_seconds,
                        r.peak_memory_bytes / 1024.0
                    ));
                }
                lines.extend(remarks(&value, "notes", "Note"));
                self.bench_log = lines.join("\n");
                self.bench_rates.bars = rows
                    .iter()
                    .map(|r| (r.label.clone(), r.logical_error_rate.unwrap_or(0.0)))
                    .collect();
                self.bench_rates.intervals = rows.iter().map(|r| r.ci_low.zip(r.ci_high)).collect();
                self.bench_runtimes.bars = rows
                    .iter()
                    .map(|r| (r.label.clone(), r.runtime_seconds))
                    .collect();
            }
            Job::Circuit => {
                let mut diagram: CircuitDiagram = serde_json::from_value(value)?;
                diagram.code += " representative circuit";
                self.remember_circuit();
                self.circ_info = format!(
                    "{}: {} qubits, {} instructions",
                    diagram.code,
                    diagram.num_qubits,
                    diagram.instructions.len()
                );
                self.circ_diagram = Some(diagram);
            }
            Job::CircuitTrace => {
                let steps: Vec<TraceStep> = serde_json::from_value(value["steps"].clone())?;
                if self.circ_trace_revision == self.circ_revision {
                    self.circ_steps = steps;
                    self.circ_info = "Playback ready.".into();
                } else {
                    // Edited while simulating; the next play or step asks again.
                    self.circ_playing = false;
                }
            }
            Job::History => {
                let result: HistoryResult = serde_json::from_value(value)?;
                self.hist_status = format!("{} row(s) from {}", result.rows.len(), result.db_path);
                self.hist_codes = result.codes;
                if self.hist_code != ALL_CODES && !self.hist_codes.contains(&self.hist_code) {
                    self.hist_code = ALL_CODES.into();
                }
                self.hist_rows = result.rows;
            }
            Job::HistoryExport => {
                self.hist_status = format!(
                    "Exported {} row(s) to {}",
                    value["rows"].as_u64().unwrap_or_default(),
                    value["path"].as_str().unwrap_or("?")
                );
            }
        }
        Ok(())
    }

    // --- views ---------------------------------------------------------------

    fn view(&self) -> Element<'_, Message> {
        let tabs = TABS.iter().fold(row![].spacing(6), |r, &(tab, label)| {
            let b = button(text(label).size(14)).on_press(Message::Tab(tab));
            r.push(if self.tab == tab {
                b.style(button::primary)
            } else {
                b.style(button::secondary)
            })
        });
        let body = match self.tab {
            Tab::Repetition => self.repetition_view(),
            Tab::Surface => self.surface_view(),
            Tab::Bloch => self.bloch_view(),
            Tab::Hardware => self.hardware_view(),
            Tab::Benchmark => self.benchmark_view(),
            Tab::Circuit => self.circuit_view(),
            Tab::History => self.history_view(),
        };
        let busy = if self.busy.iter().any(|j| *j != Job::Choices) {
            "  ·  working…"
        } else {
            ""
        };
        column![
            container(
                scrollable(tabs).direction(scrollable::Direction::Horizontal(
                    scrollable::Scrollbar::default()
                ))
            )
            .padding([10, 14]),
            rule::horizontal(1),
            container(body).padding(14).height(Fill),
            rule::horizontal(1),
            container(text(format!("{}{busy}", self.status)).size(12)).padding([4, 14]),
        ]
        .into()
    }

    fn run_button(&self, label: &'static str, job: Job) -> button::Button<'_, Message> {
        let running = self.busy.contains(&job);
        button(text(if running { "Running…" } else { label }))
            .on_press_maybe((!running).then_some(Message::Run(job)))
    }

    fn repetition_view(&self) -> Element<'_, Message> {
        let controls = group(
            "3-qubit bit-flip repetition code threshold sweep",
            column![
                form_row("physical p min", input(&self.rep_p_min, Field::RepPMin)),
                form_row("physical p max", input(&self.rep_p_max, Field::RepPMax)),
                form_row("sweep points", input(&self.rep_steps, Field::RepSteps)),
                form_row(
                    "trials per point",
                    input(&self.rep_trials, Field::RepTrials)
                ),
                form_row("random seed", input(&self.rep_seed, Field::RepSeed)),
                self.run_button("Run sweep", Job::RepetitionSweep),
            ]
            .spacing(6),
        );
        column![
            controls,
            split(
                canvas(&self.rep_plot).width(Fill).height(Fill).into(),
                log_box(&self.rep_log),
                360.0
            )
        ]
        .spacing(12)
        .into()
    }

    fn surface_view(&self) -> Element<'_, Message> {
        let rounds = self.surf_trial.as_ref().map_or(1, |t| t.rounds.max(1));
        let lattice_busy =
            self.busy.contains(&Job::SurfaceLattice) || self.busy.contains(&Job::SurfaceTrial);
        let controls = group(
            "Rotated surface code",
            column![
                row![
                    column![
                        form_row("distance", input(&self.surf_distance, Field::SurfDistance)),
                        form_row("physical error rate p", input(&self.surf_p, Field::SurfP)),
                        form_row(
                            "decoder",
                            pick_list(
                                self.decoders.clone(),
                                Some(self.surf_decoder.clone()),
                                |v| Message::Pick(Pick::SurfDecoder(v))
                            )
                            .width(Fill)
                        ),
                    ]
                    .spacing(6)
                    .width(Fill),
                    column![
                        form_row("seed", input(&self.surf_seed, Field::SurfSeed)),
                        form_row(
                            "rounds (multi-round trial)",
                            input(&self.surf_rounds, Field::SurfRounds)
                        ),
                    ]
                    .spacing(6)
                    .width(Fill),
                ]
                .spacing(20),
                row![
                    button("Rebuild lattice").on_press_maybe(
                        (!lattice_busy).then_some(Message::Run(Job::SurfaceLattice))
                    ),
                    button("Run single-round trial")
                        .on_press_maybe((!lattice_busy).then_some(Message::Run(Job::SurfaceTrial))),
                    button("Run multi-round trial")
                        .on_press_maybe((!lattice_busy).then_some(Message::SurfaceMultiround)),
                ]
                .spacing(8),
                row![
                    text("syndrome timeline round:"),
                    slider(
                        0..=rounds - 1,
                        self.surf_round.min(rounds - 1),
                        Message::SurfaceRound
                    )
                    .width(Fill),
                    text(if self.surf_trial.is_some() {
                        format!("round {} / {}", self.surf_round.min(rounds - 1), rounds - 1)
                    } else {
                        "-".into()
                    }),
                ]
                .spacing(10)
                .align_y(iced::Center),
            ]
            .spacing(8),
        );
        let drawing: Element<'_, Message> = match &self.surf_lattice {
            Some(lattice) => {
                let (defects, matched) = match &self.surf_trial {
                    Some(trial) => {
                        let r = self.surf_round.min(rounds - 1) as usize;
                        let mut set: HashSet<i64> = trial
                            .x_defect_history
                            .get(r)
                            .cloned()
                            .unwrap_or_default()
                            .into_iter()
                            .collect();
                        set.extend(trial.z_defect_history.get(r).cloned().unwrap_or_default());
                        let decode_round = r + 1 == rounds as usize;
                        (
                            set,
                            decode_round.then_some((
                                trial.x_matched_pairs.as_slice(),
                                trial.z_matched_pairs.as_slice(),
                            )),
                        )
                    }
                    None => (HashSet::new(), None),
                };
                canvas(LatticeView {
                    lattice,
                    defects,
                    matched,
                })
                .width(Fill)
                .height(Fill)
                .into()
            }
            None => container(text("Building lattice…")).center(Fill).into(),
        };
        column![controls, split(drawing, log_box(&self.surf_log), 320.0)]
            .spacing(12)
            .into()
    }

    fn bloch_view(&self) -> Element<'_, Message> {
        let busy = self.busy.contains(&Job::Bloch);
        let gates = BLOCH_GATES.iter().fold(row![].spacing(6), |r, &g| {
            r.push(button(text(g)).on_press_maybe((!busy).then_some(Message::BlochGate(g))))
        });
        let controls = group(
            "Single-qubit state (dense C++ core)",
            column![
                row![
                    gates,
                    button("Reset |0⟩")
                        .style(button::secondary)
                        .on_press_maybe((!busy).then_some(Message::BlochReset))
                ]
                .spacing(12),
                row![
                    text("elevation"),
                    slider(-90.0..=90.0, self.bloch_elevation, Message::BlochElevation).width(Fill),
                    text("azimuth"),
                    slider(-180.0..=180.0, self.bloch_azimuth, Message::BlochAzimuth).width(Fill),
                ]
                .spacing(10)
                .align_y(iced::Center),
            ]
            .spacing(8),
        );
        let info = match (&self.bloch_state, &self.bloch_error) {
            (_, Some(error)) => format!("Error:\n{error}"),
            (Some(s), None) => format!(
                "alpha = {}\nbeta  = {}\n\nBloch vector:\n  x = {:.4}\n  y = {:.4}\n  z = {:.4}\n\ntheta = {:.2} deg\n\ngates applied: {}",
                complex(s.alpha),
                complex(s.beta),
                s.vector[0],
                s.vector[1],
                s.vector[2],
                s.theta_deg,
                if self.bloch_gates.is_empty() {
                    "(none)".to_string()
                } else {
                    self.bloch_gates.join(" ")
                }
            ),
            (None, None) => "Computing state…".into(),
        };
        let vector = self
            .bloch_state
            .as_ref()
            .map_or([0.0, 0.0, 1.0], |s| s.vector);
        let sphere = canvas(Bloch {
            vector,
            elevation_deg: self.bloch_elevation,
            azimuth_deg: self.bloch_azimuth,
        })
        .width(Fill)
        .height(Fill);
        column![controls, split(sphere.into(), log_box(info), 300.0)]
            .spacing(12)
            .into()
    }

    fn hardware_view(&self) -> Element<'_, Message> {
        let profile = group(
            "Hardware calibration profile",
            row![
                form_row(
                    "preset",
                    pick_list(self.presets.clone(), Some(self.hw_preset.clone()), |v| {
                        Message::Pick(Pick::HwPreset(v))
                    })
                    .width(Fill)
                ),
                form_row("size", input(&self.hw_size, Field::HwSize)),
                self.run_button("Load profile", Job::HardwareProfile),
            ]
            .spacing(16)
            .align_y(iced::Center),
        );
        let sweep = group(
            "Noise-aware sweep",
            column![
                checkbox(self.noise_idle)
                    .label("Idle decay (T1/T2 from selected profile)")
                    .on_toggle(Message::NoiseIdle),
                checkbox(self.noise_x_basis)
                    .label("X-basis trials (bit-flip, Steane and surface only; shows Z errors from coherent, crosstalk and cosmic-ray noise)")
                    .on_toggle(Message::NoiseXBasis),
                row![
                    column![
                        form_row(
                            "Leakage probability / gate",
                            input(&self.noise_leakage, Field::NoiseLeakage)
                        ),
                        form_row(
                            "Coherent over-rotation (rad)",
                            input(&self.noise_coherent, Field::NoiseCoherent)
                        ),
                        form_row(
                            "Crosstalk strength (rad)",
                            input(&self.noise_crosstalk, Field::NoiseCrosstalk)
                        ),
                        form_row(
                            "Cosmic-ray rate / shot",
                            input(&self.noise_cosmic, Field::NoiseCosmic)
                        ),
                    ]
                    .spacing(6)
                    .width(Fill),
                    column![
                        form_row(
                            "code",
                            pick_list(self.codes.clone(), Some(self.noise_code.clone()), |v| {
                                Message::Pick(Pick::NoiseCode(v))
                            })
                            .width(Fill)
                        ),
                        form_row(
                            "decoder (surface only)",
                            pick_list(
                                self.decoders.clone(),
                                Some(self.noise_decoder.clone()),
                                |v| Message::Pick(Pick::NoiseDecoder(v))
                            )
                            .width(Fill)
                        ),
                        form_row(
                            "distance (surface only)",
                            input(&self.noise_distance, Field::NoiseDistance)
                        ),
                        form_row(
                            "trials per point",
                            input(&self.noise_trials, Field::NoiseTrials)
                        ),
                        form_row("seed", input(&self.noise_seed, Field::NoiseSeed)),
                    ]
                    .spacing(6)
                    .width(Fill),
                ]
                .spacing(20),
                self.run_button("Run noise-aware sweep", Job::NoiseSweep),
                container(
                    scrollable(text(&self.noise_log).font(Font::MONOSPACE).size(13)).width(Fill)
                )
                .height(130)
                .padding(6)
                .style(container::bordered_box),
            ]
            .spacing(8),
        );
        // Connectivity graph on the left; calibration summary and the
        // noise-aware sweep stacked on the right.
        let side = column![
            container(log_box(&self.hw_summary)).height(Length::FillPortion(2)),
            container(scrollable(sweep)).height(Length::FillPortion(3)),
        ]
        .spacing(12);
        column![
            profile,
            split(
                canvas(&self.hw_graph).width(Fill).height(Fill).into(),
                side.into(),
                720.0
            )
        ]
        .spacing(12)
        .into()
    }

    fn benchmark_view(&self) -> Element<'_, Message> {
        let checks = self.codes.iter().fold(row![].spacing(14), |r, code| {
            let c = code.clone();
            r.push(
                checkbox(self.bench_codes.contains(code))
                    .label(code.clone())
                    .on_toggle(move |on| Message::BenchCode(c.clone(), on)),
            )
        });
        let controls = group(
            "Benchmark dashboard",
            column![
                form_row("codes", checks),
                row![
                    column![
                        form_row("physical error rate p", input(&self.bench_p, Field::BenchP)),
                        form_row("trials", input(&self.bench_trials, Field::BenchTrials)),
                        form_row("seed", input(&self.bench_seed, Field::BenchSeed)),
                    ]
                    .spacing(6)
                    .width(Fill),
                    column![
                        form_row(
                            "distance (surface only)",
                            input(&self.bench_distance, Field::BenchDistance)
                        ),
                        form_row(
                            "decoder (surface only)",
                            pick_list(
                                self.decoders.clone(),
                                Some(self.bench_decoder.clone()),
                                |v| Message::Pick(Pick::BenchDecoder(v))
                            )
                            .width(Fill)
                        ),
                    ]
                    .spacing(6)
                    .width(Fill),
                ]
                .spacing(20),
                self.run_button("Run comparison", Job::Benchmark),
            ]
            .spacing(8),
        );
        let charts = column![
            canvas(&self.bench_rates).width(Fill).height(Fill),
            canvas(&self.bench_runtimes).width(Fill).height(Fill)
        ]
        .spacing(6);
        column![
            controls,
            split(charts.into(), log_box(&self.bench_log), 420.0)
        ]
        .spacing(12)
        .into()
    }

    fn circuit_view(&self) -> Element<'_, Message> {
        let controls = group(
            "Start from a code's circuit",
            row![
                form_row(
                    "code",
                    pick_list(self.codes.clone(), Some(self.circ_code.clone()), |v| {
                        Message::Pick(Pick::CircCode(v))
                    })
                    .width(Fill)
                ),
                form_row(
                    "distance (surface only)",
                    input(&self.circ_distance, Field::CircDistance)
                ),
                form_row(
                    "decoder (surface only)",
                    pick_list(
                        self.decoders.clone(),
                        Some(self.circ_decoder.clone()),
                        |v| Message::Pick(Pick::CircDecoder(v))
                    )
                    .width(Fill)
                ),
                self.run_button("Render", Job::Circuit),
            ]
            .spacing(16)
            .align_y(iced::Center),
        );
        let drawing: Element<'_, Message> = match &self.circ_diagram {
            Some(diagram) => canvas(CircuitView {
                diagram,
                steps: &self.circ_steps,
                position: self.circ_position,
                pending: self.circ_pending,
                on_click: |click| Message::Circuit(CircuitMessage::Click(click)),
            })
            .width(Fill)
            .height(Fill)
            .into(),
            None => container(text("Rendering…")).center(Fill).into(),
        };
        let send = Message::Circuit;
        let tool = |label: &'static str, tool: Option<usize>| {
            let b = button(text(label).size(13)).on_press(send(CircuitMessage::Tool(tool)));
            b.style(if self.circ_tool == tool {
                button::primary
            } else {
                button::secondary
            })
        };
        let action = |label: &'static str, message: Option<CircuitMessage>| {
            button(text(label).size(13))
                .style(button::secondary)
                .on_press_maybe(message.map(send))
        };
        let ready = self.circ_diagram.is_some();
        let tools = CIRCUIT_TOOLS
            .iter()
            .enumerate()
            .fold(row![].spacing(4), |r, (i, t)| r.push(tool(t.0, Some(i))))
            .push(tool("Erase", None));
        let edit = row![
            tools,
            action("+ qubit", ready.then_some(CircuitMessage::AddQubit)),
            action("− qubit", ready.then_some(CircuitMessage::RemoveQubit)),
            action("Undo", (!self.circ_undo.is_empty()).then_some(CircuitMessage::Undo)),
            action("Blank", ready.then_some(CircuitMessage::Blank)),
        ]
        .spacing(10);
        let last = self.circ_steps.len().saturating_sub(1) as f32;
        let play = if self.busy.contains(&Job::CircuitTrace) {
            "Simulating…"
        } else if self.circ_playing {
            "Pause"
        } else {
            "Play"
        };
        let playback = row![
            button(text(play).size(13))
                .on_press_maybe(ready.then_some(send(CircuitMessage::Play))),
            action("Back", ready.then_some(CircuitMessage::Step(-1))),
            action("Step", ready.then_some(CircuitMessage::Step(1))),
            slider(0.0..=last.max(1.0), self.circ_position, move |v| send(
                CircuitMessage::Seek(v)
            ))
            .step(1.0_f32)
            .width(Fill),
            text(format!("{:.0} / {last:.0}", self.circ_position.ceil())),
            text("speed"),
            slider(0.5..=20.0, self.circ_speed, move |v| send(
                CircuitMessage::Speed(v)
            ))
            .step(0.5_f32)
            .width(120),
            text("seed"),
            input(&self.circ_seed, Field::CircSeed).width(90),
        ]
        .spacing(10)
        .align_y(iced::Center);
        column![
            controls,
            scrollable(edit).direction(scrollable::Direction::Horizontal(
                scrollable::Scrollbar::default()
            )),
            container(drawing)
                .height(Fill)
                .style(container::bordered_box),
            playback,
            text(&self.circ_info)
        ]
        .spacing(12)
        .into()
    }

    fn history_view(&self) -> Element<'_, Message> {
        let mut options = vec![ALL_CODES.to_string()];
        options.extend(self.hist_codes.iter().cloned());
        let exporting = self.busy.contains(&Job::HistoryExport);
        let controls = group(
            "Experiment history",
            row![
                form_row(
                    "filter by code",
                    pick_list(options, Some(self.hist_code.clone()), |v| Message::Pick(
                        Pick::HistCode(v)
                    ))
                    .width(Fill)
                ),
                form_row("row limit", input(&self.hist_limit, Field::HistLimit)),
                self.run_button("Refresh", Job::History),
                button("Export CSV")
                    .on_press_maybe((!exporting).then_some(Message::Export(ExportFormat::Csv))),
                button("Export JSON")
                    .on_press_maybe((!exporting).then_some(Message::Export(ExportFormat::Json))),
            ]
            .spacing(12)
            .align_y(iced::Center),
        );
        let headers = [
            "recorded_at",
            "code",
            "p",
            "trials",
            "failures",
            "logical_error_rate",
            "95% interval",
        ];
        let cell = |s: String| -> Element<'_, Message> {
            text(s)
                .size(13)
                .font(Font::MONOSPACE)
                .width(Length::FillPortion(1))
                .into()
        };
        let header = headers.iter().fold(row![].spacing(8), |r, h| {
            r.push(text(*h).size(13).width(Length::FillPortion(1)))
        });
        let rows = Column::with_children(self.hist_rows.iter().map(|row| {
            row![
                cell(row.recorded_at.clone()),
                cell(row.code_and_decoder()),
                cell(format!("{:.4}", row.physical_error_rate)),
                cell(row.trials.to_string()),
                cell(row.logical_failures.to_string()),
                cell(format!("{:.4e}", row.logical_error_rate)),
                cell(interval(row.ci_low, row.ci_high)),
            ]
            .spacing(8)
            .into()
        }))
        .spacing(3);
        let table = container(
            column![header, rule::horizontal(1), scrollable(rows).height(Fill)].spacing(6),
        )
        .padding(8)
        .height(Fill)
        .style(container::bordered_box);
        column![controls, table, text(&self.hist_status)]
            .spacing(12)
            .into()
    }
}

fn complex([re, im]: [f64; 2]) -> String {
    let sign = if im < 0.0 { '-' } else { '+' };
    format!("{re:.4}{sign}{:.4}j", im.abs())
}

fn input(value: &str, field: Field) -> iced::widget::TextInput<'_, Message> {
    text_input("", value)
        .on_input(move |v| Message::Field(field.clone(), v))
        .width(Fill)
}

fn form_row<'a>(label: &'a str, widget: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    row![text(label).width(200), widget.into()]
        .spacing(10)
        .align_y(iced::Center)
        .into()
}

fn group<'a>(title: &'a str, content: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    container(column![text(title).size(16), content.into()].spacing(8))
        .padding(12)
        .width(Fill)
        .style(container::bordered_box)
        .into()
}

fn log_box<'a>(content: impl text::IntoFragment<'a>) -> Element<'a, Message> {
    container(
        scrollable(text(content).font(Font::MONOSPACE).size(13))
            .width(Fill)
            .height(Fill),
    )
    .padding(8)
    .height(Fill)
    .style(container::bordered_box)
    .into()
}

fn split<'a>(
    main: Element<'a, Message>,
    side: Element<'a, Message>,
    side_width: f32,
) -> Element<'a, Message> {
    row![
        container(main)
            .width(Fill)
            .height(Fill)
            .style(container::bordered_box),
        container(side).width(side_width).height(Fill)
    ]
    .spacing(12)
    .height(Fill)
    .into()
}

fn main() -> iced::Result {
    iced::application(App::new, App::update, App::view)
        .title("Riven: Fault-Tolerant Quantum Computing Research Platform")
        .theme(|_: &App| win11::theme(true))
        .subscription(App::subscription)
        .default_font(win11::FONT)
        .window_size((1180.0, 820.0))
        .run()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app() -> App {
        App::new().0
    }

    #[test]
    fn repetition_request_validates_inputs() {
        let mut app = app();
        let (op, args) = app.request(Job::RepetitionSweep).unwrap();
        assert_eq!(op, "repetition_sweep");
        assert_eq!(args["steps"], 8);
        assert_eq!(args["trials"], 20_000);
        app.rep_p_min = "0.5".into();
        app.rep_p_max = "0.1".into();
        assert!(
            app.request(Job::RepetitionSweep)
                .unwrap_err()
                .contains("strictly less")
        );
        app.rep_p_min = "abc".into();
        assert!(app.request(Job::RepetitionSweep).is_err());
        app.rep_p_min = "NaN".into();
        assert!(app.request(Job::RepetitionSweep).is_err());
        app.rep_p_min = "inf".into();
        assert!(app.request(Job::RepetitionSweep).is_err());
    }

    #[test]
    fn invalid_input_reports_without_marking_busy() {
        let mut app = app();
        app.busy.clear();
        app.bench_codes.clear();
        let _ = app.update(Message::Run(Job::Benchmark));
        assert!(!app.busy.contains(&Job::Benchmark));
        assert!(app.bench_log.contains("Select at least one code"));
    }

    #[test]
    fn surface_trial_requests_carry_rounds_only_for_multiround() {
        let app = app();
        assert!(
            app.surface_trial_request(false)
                .unwrap()
                .1
                .get("rounds")
                .is_none()
        );
        assert_eq!(app.surface_trial_request(true).unwrap().1["rounds"], 1);
    }

    #[test]
    fn repetition_results_fill_log_and_plot() {
        let mut app = app();
        app.busy.insert(Job::RepetitionSweep);
        let _ = app.update(Message::Done(
            Job::RepetitionSweep,
            Ok(json!({"points": [
                {"physical_error_rate": 0.01, "trials": 100, "logical_failures": 1, "logical_error_rate": 0.0003, "analytic_logical_error_rate": 0.000298},
                {"physical_error_rate": 0.1, "trials": 100, "logical_failures": 3, "logical_error_rate": 0.03, "analytic_logical_error_rate": 0.028},
            ]})),
        ));
        assert!(!app.busy.contains(&Job::RepetitionSweep));
        assert_eq!(app.rep_log.lines().count(), 3);
        assert_eq!(app.rep_plot.series.len(), 3);
        assert_eq!(app.rep_plot.series[2].points.len(), 2);
    }

    #[test]
    fn intervals_and_the_decoder_that_ran_are_shown() {
        let mut app = app();
        let point = json!({"physical_error_rate": 0.01, "logical_error_rate": 0.0, "ci_low": 0.0, "ci_high": 0.0375});
        let sweep = json!({"points": [point], "notes": ["union-find ran"], "warnings": []});
        let _ = app.update(Message::Done(Job::RepetitionSweep, Ok(sweep.clone())));
        assert!(app.rep_log.contains("[0.00000, 0.03750]"));
        assert_eq!(app.rep_plot.series[2].intervals, [(0.01, 0.0, 0.0375)]);
        let _ = app.update(Message::Done(Job::NoiseSweep, Ok(sweep)));
        assert!(app.noise_log.contains("[0.00000, 0.03750]"));
        assert!(app.noise_log.ends_with("\nNote: union-find ran"));

        let row = json!({"label": "surface_d3_belief_propagation", "runtime_seconds": 1.0, "peak_memory_bytes": 1.0,
            "logical_error_rate": 0.1, "ci_low": 0.05, "ci_high": 0.2});
        let bench = json!({"results": [row], "notes": ["union-find ran"]});
        let _ = app.update(Message::Done(Job::Benchmark, Ok(bench)));
        assert_eq!(app.bench_rates.intervals, [Some((0.05, 0.2))]);
        assert!(app.bench_log.contains("[0.05000, 0.20000]"));
        assert!(app.bench_log.ends_with("\nNote: union-find ran"));

        let row = json!({"recorded_at": "", "code": "surface_d3_BeliefPropagation", "physical_error_rate": 0.1,
            "trials": 100, "logical_failures": 1, "logical_error_rate": 0.01, "union_find_trials": 7});
        let history = json!({"db_path": "", "codes": [], "rows": [row]});
        let _ = app.update(Message::Done(Job::History, Ok(history)));
        assert_eq!(
            app.hist_rows[0].code_and_decoder(),
            "surface_d3_BeliefPropagation (union-find in 7 trials)"
        );
    }

    #[test]
    fn bridge_errors_are_shown_on_the_right_tab() {
        let mut app = app();
        let sweep = json!({
            "points": [{"physical_error_rate": 0.1, "logical_error_rate": 0.0}],
            "warnings": ["hidden noise"],
        });
        let _ = app.update(Message::Done(Job::NoiseSweep, Ok(sweep)));
        assert!(app.noise_log.ends_with("\nWarning: hidden noise"), "{}", app.noise_log);
        let _ = app.update(Message::Done(Job::NoiseSweep, Err("boom".into())));
        assert_eq!(app.noise_log, "Error:\nboom");
        let _ = app.update(Message::Done(Job::Choices, Err("no python".into())));
        assert!(app.status.contains("no python"));
        // A malformed payload is reported rather than panicking.
        let _ = app.update(Message::Done(Job::Circuit, Ok(json!({"unexpected": true}))));
        assert!(
            app.circ_info
                .starts_with("Error: unexpected bridge response")
        );
    }

    #[test]
    fn bloch_gate_errors_roll_back_the_sequence() {
        let mut app = app();
        app.bloch_gates.push("H");
        let _ = app.update(Message::Done(Job::Bloch, Err("native core missing".into())));
        assert!(app.bloch_gates.is_empty());
        assert!(app.bloch_error.is_some());
    }

    fn with_circuit() -> App {
        let mut app = app();
        app.busy.clear();
        let _ = app.update(Message::Done(
            Job::Circuit,
            Ok(json!({"code": "test", "num_qubits": 2, "instructions": [["h", [0]]]})),
        ));
        app
    }

    fn click(app: &mut App, qubit: usize, column: usize, gate: Option<usize>) {
        let _ = app.update(Message::Circuit(CircuitMessage::Click(CircuitClick {
            qubit,
            column,
            gate,
        })));
    }

    #[test]
    fn circuit_edits_and_undo() {
        let mut app = with_circuit();
        let cnot = CIRCUIT_TOOLS.iter().position(|t| t.1 == "cnot");
        let _ = app.update(Message::Circuit(CircuitMessage::Tool(cnot)));
        click(&mut app, 0, 9, None);
        assert_eq!(app.circ_pending, Some(0));
        click(&mut app, 1, 9, None);
        let instructions = |app: &App| app.circ_diagram.as_ref().unwrap().instructions.clone();
        let bell = vec![("h".to_string(), vec![0]), ("cnot".to_string(), vec![0, 1])];
        assert_eq!(instructions(&app), bell);
        let _ = app.update(Message::Circuit(CircuitMessage::Tool(None)));
        click(&mut app, 0, 1, Some(0));
        assert_eq!(instructions(&app), bell[1..]);
        let _ = app.update(Message::Circuit(CircuitMessage::Undo));
        assert_eq!(instructions(&app), bell);
    }

    #[test]
    fn playback_runs_to_the_end_and_edits_discard_it() {
        let mut app = with_circuit();
        let frames = json!({"steps": [
            {"bloch": [[0, 0, 1], [0, 0, 1]], "outcome": null},
            {"bloch": [[1, 0, 0], [0, 0, 1]], "outcome": null},
        ]});
        let _ = app.update(Message::Circuit(CircuitMessage::Play));
        assert!(app.busy.contains(&Job::CircuitTrace) && app.circ_playing);
        let _ = app.update(Message::Done(Job::CircuitTrace, Ok(frames.clone())));
        for _ in 0..100 {
            let _ = app.update(Message::Circuit(CircuitMessage::Tick));
        }
        assert_eq!((app.circ_position, app.circ_playing), (1.0, false));

        // A result for a circuit that has been edited since is ignored.
        click(&mut app, 0, 9, None);
        assert!(app.circ_steps.is_empty());
        let _ = app.update(Message::Circuit(CircuitMessage::Play));
        click(&mut app, 0, 9, None);
        let _ = app.update(Message::Done(Job::CircuitTrace, Ok(frames)));
        assert!(app.circ_steps.is_empty() && !app.circ_playing);
    }

    #[test]
    fn complex_formatting_matches_python_style() {
        assert_eq!(complex([0.25, 0.0]), "0.2500+0.0000j");
        assert_eq!(complex([0.0, -0.5]), "0.0000-0.5000j");
    }
}
