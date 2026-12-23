//! Canvas drawings that replace the matplotlib figures of the old PySide6 UI:
//! log-log threshold plots, bar charts, the surface-code lattice, the Bloch
//! sphere, hardware connectivity graphs and circuit diagrams.

use std::collections::{HashMap, HashSet};

use iced::alignment::{Horizontal, Vertical};
use iced::widget::canvas::{self, Frame, Geometry, LineDash, Path, Stroke, Text};
use iced::{Color, Point, Rectangle, Renderer, Size, Theme, Vector, mouse};
use serde::Deserialize;

pub const RED: Color = Color::from_rgb(
    0xC4 as f32 / 255.0,
    0x4E as f32 / 255.0,
    0x52 as f32 / 255.0,
);
pub const BLUE: Color = Color::from_rgb(
    0x4C as f32 / 255.0,
    0x72 as f32 / 255.0,
    0xB0 as f32 / 255.0,
);
pub const ORANGE: Color = Color::from_rgb(
    0xDD as f32 / 255.0,
    0x84 as f32 / 255.0,
    0x52 as f32 / 255.0,
);

fn fg(theme: &Theme) -> Color {
    theme.palette().text
}

fn faded(color: Color, alpha: f32) -> Color {
    Color { a: alpha, ..color }
}

fn label(
    frame: &mut Frame,
    content: impl Into<String>,
    position: Point,
    size: f32,
    color: Color,
    h: Horizontal,
    v: Vertical,
) {
    frame.fill_text(Text {
        content: content.into(),
        position,
        color,
        size: size.into(),
        align_x: h.into(),
        align_y: v,
        ..Text::default()
    });
}

fn line(frame: &mut Frame, a: Point, b: Point, color: Color, width: f32) {
    frame.stroke(
        &Path::line(a, b),
        Stroke::default().with_color(color).with_width(width),
    );
}

fn dashed(frame: &mut Frame, a: Point, b: Point, color: Color, width: f32) {
    frame.stroke(
        &Path::line(a, b),
        Stroke {
            line_dash: LineDash {
                segments: &[6.0, 4.0],
                offset: 0,
            },
            ..Stroke::default().with_color(color).with_width(width)
        },
    );
}

fn empty(frame: &mut Frame, theme: &Theme, bounds: Size, message: &str) {
    label(
        frame,
        message,
        Point::new(bounds.width / 2.0, bounds.height / 2.0),
        14.0,
        faded(fg(theme), 0.6),
        Horizontal::Center,
        Vertical::Center,
    );
}

/// Maps data points into a rectangle, square and centered, with equal x/y scale.
struct Fit {
    scale: f32,
    offset: Vector,
}

impl Fit {
    fn new(points: impl Iterator<Item = (f32, f32)>, area: Rectangle) -> Option<Self> {
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        let mut any = false;
        for (x, y) in points {
            any = true;
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        if !any {
            return None;
        }
        let span = (max_x - min_x).max(max_y - min_y).max(1e-6);
        let scale = area.width.min(area.height) / span;
        let offset = Vector::new(
            area.x + (area.width - (max_x - min_x) * scale) / 2.0 - min_x * scale,
            area.y + (area.height - (max_y - min_y) * scale) / 2.0 - min_y * scale,
        );
        Some(Self { scale, offset })
    }

    /// Data y grows downward here (row index), matching screen space.
    fn at(&self, x: f32, y: f32) -> Point {
        Point::new(
            x * self.scale + self.offset.x,
            y * self.scale + self.offset.y,
        )
    }
}

// --- Log-scale threshold plot -------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeriesStyle {
    Line,
    Markers,
    Dashed,
}

#[derive(Debug, Clone)]
pub struct Series {
    pub label: String,
    pub color: Color,
    pub style: SeriesStyle,
    pub points: Vec<(f64, f64)>,
    /// Vertical error bars `(x, low, high)`. A `low` of zero reaches down to
    /// the axis; without a point (rate zero) the bar marks an upper bound.
    pub intervals: Vec<(f64, f64, f64)>,
}

#[derive(Debug, Clone, Default)]
pub struct LogPlot {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub series: Vec<Series>,
}

impl LogPlot {
    fn positive_points(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.series
            .iter()
            .flat_map(|s| {
                let ends = s
                    .intervals
                    .iter()
                    .flat_map(|&(x, low, high)| [(x, low), (x, high)]);
                s.points.iter().copied().chain(ends)
            })
            .filter(|(x, y)| x.is_finite() && y.is_finite() && *x > 0.0 && *y > 0.0)
    }
}

fn decade_bounds(values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for v in values {
        if !v.is_finite() || v <= 0.0 {
            continue;
        }
        lo = lo.min(v.log10());
        hi = hi.max(v.log10());
    }
    (lo <= hi).then(|| {
        let (lo, hi) = (lo.floor(), hi.ceil());
        if lo == hi {
            (lo - 1.0, hi + 1.0)
        } else {
            (lo, hi)
        }
    })
}

impl<Message> canvas::Program<Message> for LogPlot {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let text_color = fg(theme);
        let (Some(xr), Some(yr)) = (
            decade_bounds(self.positive_points().map(|p| p.0)),
            decade_bounds(self.positive_points().map(|p| p.1)),
        ) else {
            empty(
                &mut frame,
                theme,
                bounds.size(),
                "Run the sweep to plot results",
            );
            return vec![frame.into_geometry()];
        };
        let area = Rectangle::new(
            Point::new(64.0, 34.0),
            Size::new(
                (bounds.width - 84.0).max(10.0),
                (bounds.height - 84.0).max(10.0),
            ),
        );
        let to_screen = |x: f64, y: f64| {
            let fx = ((x.log10() - xr.0) / (xr.1 - xr.0)) as f32;
            let fy = ((y.log10() - yr.0) / (yr.1 - yr.0)) as f32;
            Point::new(area.x + fx * area.width, area.y + (1.0 - fy) * area.height)
        };

        // Grid and decade ticks.
        let grid = faded(text_color, 0.12);
        let mut d = xr.0;
        while d <= xr.1 + 1e-9 {
            let p = to_screen(10f64.powf(d), 10f64.powf(yr.0));
            line(
                &mut frame,
                Point::new(p.x, area.y),
                Point::new(p.x, area.y + area.height),
                grid,
                1.0,
            );
            label(
                &mut frame,
                format!("1e{d:.0}"),
                Point::new(p.x, area.y + area.height + 6.0),
                11.0,
                text_color,
                Horizontal::Center,
                Vertical::Top,
            );
            d += 1.0;
        }
        let mut d = yr.0;
        while d <= yr.1 + 1e-9 {
            let p = to_screen(10f64.powf(xr.0), 10f64.powf(d));
            line(
                &mut frame,
                Point::new(area.x, p.y),
                Point::new(area.x + area.width, p.y),
                grid,
                1.0,
            );
            label(
                &mut frame,
                format!("1e{d:.0}"),
                Point::new(area.x - 6.0, p.y),
                11.0,
                text_color,
                Horizontal::Right,
                Vertical::Center,
            );
            d += 1.0;
        }
        frame.stroke(
            &Path::rectangle(area.position(), area.size()),
            Stroke::default()
                .with_color(faded(text_color, 0.5))
                .with_width(1.0),
        );

        for series in &self.series {
            for &(x, low, high) in &series.intervals {
                if !(x > 0.0 && high > 0.0) {
                    continue;
                }
                let top = to_screen(x, high);
                let bottom = if low > 0.0 {
                    to_screen(x, low)
                } else {
                    Point::new(top.x, area.y + area.height)
                };
                line(&mut frame, top, bottom, series.color, 1.5);
                for end in [top, bottom] {
                    line(
                        &mut frame,
                        Point::new(end.x - 4.0, end.y),
                        Point::new(end.x + 4.0, end.y),
                        series.color,
                        1.5,
                    );
                }
            }
            let pts: Vec<Point> = series
                .points
                .iter()
                .filter(|(x, y)| x.is_finite() && y.is_finite() && *x > 0.0 && *y > 0.0)
                .map(|(x, y)| to_screen(*x, *y))
                .collect();
            match series.style {
                SeriesStyle::Markers => {
                    for p in &pts {
                        frame.fill(&Path::circle(*p, 4.5), series.color);
                    }
                }
                SeriesStyle::Line | SeriesStyle::Dashed => {
                    for pair in pts.windows(2) {
                        if series.style == SeriesStyle::Line {
                            line(&mut frame, pair[0], pair[1], series.color, 2.0);
                        } else {
                            dashed(&mut frame, pair[0], pair[1], series.color, 1.2);
                        }
                    }
                }
            }
        }

        label(
            &mut frame,
            &self.title,
            Point::new(bounds.width / 2.0, 8.0),
            14.0,
            text_color,
            Horizontal::Center,
            Vertical::Top,
        );
        label(
            &mut frame,
            &self.x_label,
            Point::new(area.x + area.width / 2.0, bounds.height - 6.0),
            12.0,
            text_color,
            Horizontal::Center,
            Vertical::Bottom,
        );
        label(
            &mut frame,
            &self.y_label,
            Point::new(6.0, 14.0),
            12.0,
            text_color,
            Horizontal::Left,
            Vertical::Top,
        );
        for (i, series) in self.series.iter().enumerate() {
            let y = area.y + 10.0 + i as f32 * 16.0;
            let x = area.x + 10.0;
            frame.fill(
                &Path::rectangle(Point::new(x, y - 4.0), Size::new(12.0, 8.0)),
                series.color,
            );
            label(
                &mut frame,
                &series.label,
                Point::new(x + 18.0, y),
                11.0,
                text_color,
                Horizontal::Left,
                Vertical::Center,
            );
        }
        vec![frame.into_geometry()]
    }
}

// --- Bar chart -------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct BarChart {
    pub y_label: String,
    pub color: Option<Color>,
    pub bars: Vec<(String, f64)>,
    /// Error bars `(low, high)`, one per bar; empty for none.
    pub intervals: Vec<Option<(f64, f64)>>,
}

impl<Message> canvas::Program<Message> for BarChart {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let text_color = fg(theme);
        if self.bars.is_empty() {
            empty(
                &mut frame,
                theme,
                bounds.size(),
                "Run the comparison to chart results",
            );
            return vec![frame.into_geometry()];
        }
        let area = Rectangle::new(
            Point::new(70.0, 24.0),
            Size::new(
                (bounds.width - 90.0).max(10.0),
                (bounds.height - 58.0).max(10.0),
            ),
        );
        let max = self
            .bars
            .iter()
            .map(|(_, v)| *v)
            .chain(self.intervals.iter().flatten().map(|(_, high)| *high))
            .map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 })
            .fold(0.0_f64, f64::max)
            .max(1e-12);
        for i in 0..=4 {
            let frac = i as f32 / 4.0;
            let y = area.y + area.height * (1.0 - frac);
            line(
                &mut frame,
                Point::new(area.x, y),
                Point::new(area.x + area.width, y),
                faded(text_color, 0.12),
                1.0,
            );
            label(
                &mut frame,
                format!("{:.3e}", max * f64::from(frac)),
                Point::new(area.x - 6.0, y),
                10.0,
                text_color,
                Horizontal::Right,
                Vertical::Center,
            );
        }
        let slot = area.width / self.bars.len() as f32;
        for (i, (name, value)) in self.bars.iter().enumerate() {
            let safe_val = if value.is_finite() { value.max(0.0) } else { 0.0 };
            let h = (safe_val / max) as f32 * area.height;
            let x = area.x + slot * i as f32 + slot * 0.15;
            frame.fill(
                &Path::rectangle(
                    Point::new(x, area.y + area.height - h),
                    Size::new(slot * 0.7, h),
                ),
                self.color.unwrap_or(BLUE),
            );
            if let Some(&Some((low, high))) = self.intervals.get(i) {
                let y = |v: f64| area.y + area.height * (1.0 - (v / max) as f32);
                let center = x + slot * 0.35;
                line(
                    &mut frame,
                    Point::new(center, y(low)),
                    Point::new(center, y(high)),
                    text_color,
                    1.5,
                );
                for end in [low, high] {
                    line(
                        &mut frame,
                        Point::new(center - 5.0, y(end)),
                        Point::new(center + 5.0, y(end)),
                        text_color,
                        1.5,
                    );
                }
            }
            label(
                &mut frame,
                name,
                Point::new(x + slot * 0.35, area.y + area.height + 6.0),
                11.0,
                text_color,
                Horizontal::Center,
                Vertical::Top,
            );
        }
        line(
            &mut frame,
            Point::new(area.x, area.y + area.height),
            Point::new(area.x + area.width, area.y + area.height),
            faded(text_color, 0.6),
            1.0,
        );
        label(
            &mut frame,
            &self.y_label,
            Point::new(6.0, 4.0),
            12.0,
            text_color,
            Horizontal::Left,
            Vertical::Top,
        );
        vec![frame.into_geometry()]
    }
}

// --- Surface-code lattice ------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct Check {
    pub kind: String,
    pub ancilla: i64,
    pub data: Vec<i64>,
    pub row: f32,
    pub col: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LatticeGeometry {
    pub distance: i64,
    pub num_data: i64,
    pub num_ancilla: i64,
    pub checks: Vec<Check>,
    pub logical_x: Vec<i64>,
    pub logical_z: Vec<i64>,
}

/// Decoder matching: (ancilla, partner ancilla or `None` for the boundary).
pub type MatchedPairs<'a> = &'a [(i64, Option<i64>)];

/// One placed circuit instruction: (column, gate label, qubits).
pub type PlacedGate<'a> = (usize, &'a str, &'a [usize], usize);

#[derive(Debug, Clone)]
pub struct LatticeView<'a> {
    pub lattice: &'a LatticeGeometry,
    pub defects: HashSet<i64>,
    pub matched: Option<(MatchedPairs<'a>, MatchedPairs<'a>)>,
}

impl<Message> canvas::Program<Message> for LatticeView<'_> {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let text_color = fg(theme);
        let d = self.lattice.distance.max(1);
        let data_pos = |q: i64| ((q % d) as f32, (q / d) as f32);
        let area = Rectangle::new(
            Point::new(40.0, 60.0),
            Size::new(
                (bounds.width - 80.0).max(10.0),
                (bounds.height - 100.0).max(10.0),
            ),
        );
        let coords = (0..self.lattice.num_data).map(data_pos).chain(
            self.lattice
                .checks
                .iter()
                .map(|c| (c.col + 0.5, c.row + 0.5)),
        );
        let Some(fit) = Fit::new(coords, area) else {
            empty(&mut frame, theme, bounds.size(), "Build a lattice to begin");
            return vec![frame.into_geometry()];
        };
        let at = |(x, y): (f32, f32)| fit.at(x, y);

        for (qubits, color) in [
            (&self.lattice.logical_x, RED),
            (&self.lattice.logical_z, BLUE),
        ] {
            let pts: Vec<Point> = qubits.iter().map(|q| at(data_pos(*q))).collect();
            for pair in pts.windows(2) {
                line(&mut frame, pair[0], pair[1], faded(color, 0.5), 6.0);
            }
        }

        let mut ancilla_pos = HashMap::new();
        for check in &self.lattice.checks {
            let c = at((check.col + 0.5, check.row + 0.5));
            ancilla_pos.insert(check.ancilla, c);
            let color = if check.kind == "X" { RED } else { BLUE };
            for q in &check.data {
                line(&mut frame, c, at(data_pos(*q)), faded(color, 0.25), 1.0);
            }
        }
        for check in &self.lattice.checks {
            let c = ancilla_pos[&check.ancilla];
            let color = if check.kind == "X" { RED } else { BLUE };
            let fired = self.defects.contains(&check.ancilla);
            let r = if fired { 9.0 } else { 6.0 };
            let shape = if check.kind == "X" {
                Path::rectangle(Point::new(c.x - r, c.y - r), Size::new(2.0 * r, 2.0 * r))
            } else {
                Path::new(|b| {
                    b.move_to(Point::new(c.x, c.y - r * 1.3));
                    b.line_to(Point::new(c.x + r * 1.3, c.y));
                    b.line_to(Point::new(c.x, c.y + r * 1.3));
                    b.line_to(Point::new(c.x - r * 1.3, c.y));
                    b.close();
                })
            };
            frame.fill(&shape, faded(color, 0.92));
            if fired {
                frame.stroke(
                    &shape,
                    Stroke::default().with_color(text_color).with_width(2.0),
                );
            }
        }
        for q in 0..self.lattice.num_data {
            let p = at(data_pos(q));
            frame.fill(&Path::circle(p, 7.0), text_color);
            label(
                &mut frame,
                q.to_string(),
                Point::new(p.x + 8.0, p.y - 8.0),
                10.0,
                text_color,
                Horizontal::Left,
                Vertical::Bottom,
            );
        }
        if let Some((x_pairs, z_pairs)) = self.matched {
            for (color, pairs) in [(RED, x_pairs), (BLUE, z_pairs)] {
                for (a, b) in pairs {
                    let Some(pa) = ancilla_pos.get(a).copied() else {
                        continue;
                    };
                    let pb = b
                        .and_then(|b| ancilla_pos.get(&b).copied())
                        .unwrap_or(Point::new(pa.x + 0.15 * fit.scale, pa.y - 0.15 * fit.scale));
                    dashed(&mut frame, pa, pb, color, 2.5);
                }
            }
        }
        let note = if self.matched.is_some() {
            ", dashed = decoder matching"
        } else {
            ""
        };
        label(
            &mut frame,
            format!("Distance-{} rotated surface code", self.lattice.distance),
            Point::new(bounds.width / 2.0, 8.0),
            14.0,
            text_color,
            Horizontal::Center,
            Vertical::Top,
        );
        label(
            &mut frame,
            format!(
                "squares = X checks, diamonds = Z checks, ringed = fired this round{note}; red/blue bands = logical X/Z"
            ),
            Point::new(bounds.width / 2.0, 28.0),
            11.0,
            faded(text_color, 0.8),
            Horizontal::Center,
            Vertical::Top,
        );
        vec![frame.into_geometry()]
    }
}

// --- Bloch sphere ------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct Bloch {
    pub vector: [f64; 3],
    pub elevation_deg: f32,
    pub azimuth_deg: f32,
}

impl Bloch {
    /// Orthographic projection of a point on/in the unit sphere: returns the
    /// screen offset (x right, y up) and depth (towards the viewer).
    fn project(&self, p: [f64; 3]) -> (f32, f32, f32) {
        let (az, el) = (
            f64::from(self.azimuth_deg).to_radians(),
            f64::from(self.elevation_deg).to_radians(),
        );
        let (x, y, z) = (p[0], p[1], p[2]);
        let xr = x * az.cos() + y * az.sin();
        let yr = -x * az.sin() + y * az.cos();
        let depth = xr * el.cos() + z * el.sin();
        let up = -xr * el.sin() + z * el.cos();
        (yr as f32, up as f32, depth as f32)
    }
}

impl<Message> canvas::Program<Message> for Bloch {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let text_color = fg(theme);
        let center = Point::new(bounds.width / 2.0, bounds.height / 2.0 + 10.0);
        let radius = (bounds.width.min(bounds.height) / 2.0 - 40.0).max(20.0);
        let to_screen = |p: [f64; 3]| {
            let (sx, sy, depth) = self.project(p);
            (
                Point::new(center.x + sx * radius, center.y - sy * radius),
                depth,
            )
        };
        frame.stroke(
            &Path::circle(center, radius),
            Stroke::default()
                .with_color(faded(text_color, 0.35))
                .with_width(1.0),
        );
        // Wireframe: latitude and longitude circles.
        let ring = |f: &dyn Fn(f64) -> [f64; 3]| -> Vec<(Point, f32)> {
            (0..=72)
                .map(|i| to_screen(f(f64::from(i) / 72.0 * std::f64::consts::TAU)))
                .collect()
        };
        let mut rings: Vec<Vec<(Point, f32)>> = Vec::new();
        for lat in [-60.0_f64, -30.0, 0.0, 30.0, 60.0] {
            let (c, s) = (lat.to_radians().cos(), lat.to_radians().sin());
            rings.push(ring(&|t| [c * t.cos(), c * t.sin(), s]));
        }
        for lon in [0.0_f64, 45.0, 90.0, 135.0] {
            let (c, s) = (lon.to_radians().cos(), lon.to_radians().sin());
            rings.push(ring(&|t| [c * t.sin(), s * t.sin(), t.cos()]));
        }
        for points in rings {
            for pair in points.windows(2) {
                let alpha = if pair[0].1 >= 0.0 { 0.35 } else { 0.12 };
                line(
                    &mut frame,
                    pair[0].0,
                    pair[1].0,
                    faded(text_color, alpha),
                    0.8,
                );
            }
        }
        for (axis, name) in [
            ([1.0, 0.0, 0.0], "X"),
            ([0.0, 1.0, 0.0], "Y"),
            ([0.0, 0.0, 1.0], "Z"),
        ] {
            let (tip, _) = to_screen([axis[0] * 1.15, axis[1] * 1.15, axis[2] * 1.15]);
            let (neg, _) = to_screen([-axis[0], -axis[1], -axis[2]]);
            dashed(&mut frame, neg, tip, faded(text_color, 0.5), 1.0);
            label(
                &mut frame,
                name,
                tip,
                13.0,
                text_color,
                Horizontal::Center,
                Vertical::Center,
            );
        }
        let (zero, _) = to_screen([0.0, 0.0, 1.0]);
        let (one, _) = to_screen([0.0, 0.0, -1.0]);
        label(
            &mut frame,
            "|0⟩",
            Point::new(zero.x + 14.0, zero.y),
            12.0,
            text_color,
            Horizontal::Left,
            Vertical::Center,
        );
        label(
            &mut frame,
            "|1⟩",
            Point::new(one.x + 14.0, one.y),
            12.0,
            text_color,
            Horizontal::Left,
            Vertical::Center,
        );
        let (tip, _) = to_screen(self.vector);
        line(&mut frame, center, tip, RED, 3.0);
        frame.fill(&Path::circle(tip, 5.5), RED);
        label(
            &mut frame,
            "Bloch sphere",
            Point::new(bounds.width / 2.0, 8.0),
            14.0,
            text_color,
            Horizontal::Center,
            Vertical::Top,
        );
        vec![frame.into_geometry()]
    }
}

// --- Hardware connectivity -----------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct Connectivity {
    pub num_qubits: usize,
    pub edges: Vec<(usize, usize)>,
}

impl<Message> canvas::Program<Message> for Connectivity {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let text_color = fg(theme);
        if self.num_qubits == 0 {
            empty(&mut frame, theme, bounds.size(), "Load a hardware profile");
            return vec![frame.into_geometry()];
        }
        let center = Point::new(bounds.width / 2.0, bounds.height / 2.0 + 10.0);
        let radius = (bounds.width.min(bounds.height) / 2.0 - 40.0).max(20.0);
        let pos = |i: usize| {
            let a = std::f32::consts::TAU * i as f32 / self.num_qubits as f32;
            Point::new(center.x + radius * a.cos(), center.y - radius * a.sin())
        };
        for &(a, b) in &self.edges {
            if a < self.num_qubits && b < self.num_qubits {
                line(&mut frame, pos(a), pos(b), faded(text_color, 0.3), 1.0);
            }
        }
        for i in 0..self.num_qubits {
            let p = pos(i);
            frame.fill(&Path::circle(p, 7.0), BLUE);
            label(
                &mut frame,
                i.to_string(),
                Point::new(p.x + 8.0, p.y - 8.0),
                10.0,
                text_color,
                Horizontal::Left,
                Vertical::Bottom,
            );
        }
        label(
            &mut frame,
            format!("Connectivity ({} edges)", self.edges.len()),
            Point::new(bounds.width / 2.0, 8.0),
            14.0,
            text_color,
            Horizontal::Center,
            Vertical::Top,
        );
        vec![frame.into_geometry()]
    }
}

// --- Circuit diagram ---------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct CircuitDiagram {
    pub code: String,
    pub num_qubits: usize,
    pub instructions: Vec<(String, Vec<usize>)>,
}

impl CircuitDiagram {
    /// Greedy column layout: each instruction goes one column right of the
    /// latest instruction touching any wire it spans (same as the old UI).
    pub fn layout(&self) -> (Vec<PlacedGate<'_>>, usize) {
        let mut column = vec![0usize; self.num_qubits];
        let mut placed = Vec::new();
        for (index, (name, qubits)) in self.instructions.iter().enumerate() {
            let (Some(&lo), Some(&hi)) = (qubits.iter().min(), qubits.iter().max()) else {
                continue;
            };
            if hi >= self.num_qubits {
                continue;
            }
            let col = column[lo..=hi].iter().copied().max().unwrap_or(0) + 1;
            column[lo..=hi].iter_mut().for_each(|c| *c = col);
            placed.push((col, name.as_str(), qubits.as_slice(), index));
        }
        (placed, column.into_iter().max().unwrap_or(0) + 1)
    }

    /// Adds a gate at a clicked column: before the first gate at or right of it
    /// on any of the same wires, otherwise at the end.
    pub fn insert(&mut self, name: &str, qubits: Vec<usize>, column: usize) {
        let at = self
            .layout()
            .0
            .iter()
            .find(|(col, _, on, _)| *col >= column && on.iter().any(|q| qubits.contains(q)))
            .map_or(self.instructions.len(), |g| g.3);
        self.instructions.insert(at, (name.to_string(), qubits));
    }

    /// Adds a wire at the bottom.
    pub fn add_qubit(&mut self) {
        self.num_qubits += 1;
    }

    /// Removes the bottom wire and every gate on it.
    pub fn remove_qubit(&mut self) {
        if self.num_qubits > 1 {
            self.num_qubits -= 1;
            let n = self.num_qubits;
            self.instructions.retain(|(_, on)| on.iter().all(|&q| q < n));
        }
    }
}

/// One playback frame: the register after an instruction (frame 0 is the start).
#[derive(Debug, Clone, Deserialize)]
pub struct TraceStep {
    pub bloch: Vec<[f32; 3]>,
    pub outcome: Option<u8>,
}

/// Where the user clicked: a wire, a layout column, and the gate drawn there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CircuitClick {
    pub qubit: usize,
    pub column: usize,
    pub gate: Option<usize>,
}

/// A circuit that can be clicked on and played back.
pub struct CircuitView<'a, Message> {
    pub diagram: &'a CircuitDiagram,
    pub steps: &'a [TraceStep],
    /// Playback position: `2.5` is halfway through the third instruction.
    pub position: f32,
    /// First qubit of a two-qubit gate waiting for its second.
    pub pending: Option<usize>,
    pub on_click: fn(CircuitClick) -> Message,
}

/// Shared by drawing and hit-testing so clicks always land on what is shown.
struct CircuitGrid {
    columns: usize,
    col_w: f32,
    row_h: f32,
}

impl CircuitGrid {
    const LEFT: f32 = 44.0;
    const TOP: f32 = 36.0;
    /// Room for the state dials at the end of the wires.
    const RIGHT: f32 = 90.0;

    fn new(num_qubits: usize, columns: usize, bounds: Size) -> Self {
        Self {
            columns,
            col_w: ((bounds.width - Self::LEFT - Self::RIGHT) / (columns as f32 + 1.0))
                .clamp(14.0, 60.0),
            row_h: ((bounds.height - Self::TOP - 16.0) / num_qubits.max(1) as f32)
                .clamp(10.0, 44.0),
        }
    }

    fn at(&self, col: usize, q: usize) -> Point {
        Point::new(
            Self::LEFT + col as f32 * self.col_w,
            Self::TOP + q as f32 * self.row_h + self.row_h / 2.0,
        )
    }

    fn radius(&self) -> f32 {
        (self.col_w.min(self.row_h) * 0.42).max(5.0)
    }

    /// Nearest `(column, qubit)`; column 0 is left of the first gate.
    fn locate(&self, p: Point, num_qubits: usize) -> Option<(usize, usize)> {
        let q = ((p.y - Self::TOP) / self.row_h).floor();
        let col = ((p.x - Self::LEFT) / self.col_w).round();
        let on_wires = q >= 0.0 && (q as usize) < num_qubits;
        (on_wires && col >= 0.0).then(|| ((col as usize).clamp(1, self.columns.max(1)), q as usize))
    }
}

impl<Message> CircuitView<'_, Message> {
    fn click_at(&self, p: Point, size: Size) -> Option<CircuitClick> {
        let (placed, columns) = self.diagram.layout();
        let grid = CircuitGrid::new(self.diagram.num_qubits, columns, size);
        let (column, qubit) = grid.locate(p, self.diagram.num_qubits)?;
        let gate = placed
            .iter()
            .find(|g| g.0 == column && g.2.contains(&qubit))
            .map(|g| g.3);
        Some(CircuitClick {
            qubit,
            column,
            gate,
        })
    }

    /// Each qubit's Bloch vector at the playback position.
    fn bloch(&self, q: usize) -> Option<[f32; 3]> {
        let last = self.steps.len().checked_sub(1)?;
        let at = self.position.clamp(0.0, last as f32);
        let (i, t) = (at.floor() as usize, at.fract());
        let a = self.steps[i].bloch.get(q)?;
        let b = self.steps[(i + 1).min(last)].bloch.get(q)?;
        Some(std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t))
    }
}

impl<Message> canvas::Program<Message> for CircuitView<'_, Message> {
    type State = Option<Point>;

    fn update(
        &self,
        hover: &mut Option<Point>,
        event: &canvas::Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<canvas::Action<Message>> {
        match event {
            canvas::Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                let click = self.click_at(cursor.position_in(bounds)?, bounds.size())?;
                Some(canvas::Action::publish((self.on_click)(click)).and_capture())
            }
            canvas::Event::Mouse(mouse::Event::CursorMoved { .. } | mouse::Event::CursorLeft) => {
                let now = cursor.position_in(bounds);
                let changed = *hover != now;
                *hover = now;
                changed.then(canvas::Action::request_redraw)
            }
            _ => None,
        }
    }

    fn mouse_interaction(
        &self,
        _hover: &Option<Point>,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Interaction {
        let over = cursor
            .position_in(bounds)
            .and_then(|p| self.click_at(p, bounds.size()));
        if over.is_some() {
            mouse::Interaction::Pointer
        } else {
            mouse::Interaction::default()
        }
    }

    fn draw(
        &self,
        hover: &Option<Point>,
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let text_color = fg(theme);
        let n = self.diagram.num_qubits;
        let (placed, max_col) = self.diagram.layout();
        let grid = CircuitGrid::new(n, max_col, bounds.size());
        let r = grid.radius();
        // The instruction being played, and everything before it.
        let playing = !self.steps.is_empty() && self.position > 0.0;
        let current = (self.position.ceil() as usize).checked_sub(1);

        if let Some(col) = current.filter(|_| playing).and_then(|c| {
            placed.iter().find(|g| g.3 == c).map(|g| g.0)
        }) {
            let top = grid.at(col, 0);
            frame.fill_rectangle(
                Point::new(top.x - grid.col_w / 2.0, CircuitGrid::TOP),
                Size::new(grid.col_w, grid.row_h * n as f32),
                faded(ORANGE, 0.18),
            );
        }
        for q in 0..n {
            line(
                &mut frame,
                grid.at(0, q),
                grid.at(max_col, q),
                faded(text_color, 0.3),
                0.8,
            );
            label(
                &mut frame,
                format!("q{q}"),
                Point::new(CircuitGrid::LEFT - 8.0, grid.at(0, q).y),
                11.0,
                if self.pending == Some(q) {
                    ORANGE
                } else {
                    text_color
                },
                Horizontal::Right,
                Vertical::Center,
            );
        }
        for (col, name, qubits, index) in placed {
            let lo = *qubits.iter().min().unwrap_or(&0);
            let hi = *qubits.iter().max().unwrap_or(&0);
            let color = if playing && current == Some(index) {
                ORANGE
            } else if playing && current.is_some_and(|c| index < c) {
                faded(text_color, 0.45)
            } else {
                text_color
            };
            if qubits.len() > 1 {
                line(
                    &mut frame,
                    grid.at(col, lo),
                    grid.at(col, hi),
                    faded(color, 0.6),
                    1.2,
                );
            }
            for &q in qubits {
                let c = grid.at(col, q);
                frame.fill(&Path::circle(c, r), theme.palette().background);
                frame.stroke(
                    &Path::circle(c, r),
                    Stroke::default().with_color(color).with_width(1.2),
                );
                // Long labels ("measure") are cut to fit inside the circle.
                let outcome = (name == "measure" && playing && current.is_some_and(|c| index <= c))
                    .then(|| self.steps.get(index + 1).and_then(|s| s.outcome))
                    .flatten();
                let short = match outcome {
                    Some(bit) => bit.to_string(),
                    None => name.chars().take(4).collect(),
                };
                label(
                    &mut frame,
                    short,
                    c,
                    (r * 0.75).clamp(7.0, 12.0),
                    color,
                    Horizontal::Center,
                    Vertical::Center,
                );
            }
        }

        // State at the end of each wire: the arrow is the Bloch vector seen from
        // the side (up = |0>, right = |+>) and shrinks as the qubit gets entangled.
        for q in 0..n {
            let Some([x, _, z]) = self.bloch(q) else {
                break;
            };
            let radius = (grid.row_h * 0.42).clamp(4.0, 16.0);
            let c = Point::new(
                grid.at(max_col, q).x + radius + 10.0,
                grid.at(0, q).y,
            );
            frame.stroke(
                &Path::circle(c, radius),
                Stroke::default()
                    .with_color(faded(text_color, 0.5))
                    .with_width(1.0),
            );
            line(
                &mut frame,
                c,
                Point::new(c.x + x * radius, c.y - z * radius),
                BLUE,
                2.0,
            );
            frame.fill(&Path::circle(c, 1.5), BLUE);
            label(
                &mut frame,
                format!("P(1)={:.2}", (1.0 - z) / 2.0),
                Point::new(c.x + radius + 4.0, c.y),
                (grid.row_h * 0.5).clamp(6.0, 11.0),
                text_color,
                Horizontal::Left,
                Vertical::Center,
            );
        }

        if let Some((col, q)) = hover.and_then(|p| grid.locate(p, n)) {
            frame.stroke(
                &Path::circle(grid.at(col, q), r + 2.0),
                Stroke::default()
                    .with_color(faded(BLUE, 0.8))
                    .with_width(1.5),
            );
        }
        label(
            &mut frame,
            format!(
                "{} ({} instructions)",
                self.diagram.code,
                self.diagram.instructions.len()
            ),
            Point::new(bounds.width / 2.0, 8.0),
            14.0,
            text_color,
            Horizontal::Center,
            Vertical::Top,
        );
        vec![frame.into_geometry()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decade_bounds_round_out_to_whole_decades() {
        assert_eq!(decade_bounds([0.01, 0.4].into_iter()), Some((-2.0, 0.0)));
        assert_eq!(decade_bounds([0.1].into_iter()), Some((-2.0, 0.0)));
        assert_eq!(decade_bounds(std::iter::empty()), None);
        assert_eq!(
            decade_bounds([f64::NAN, f64::INFINITY, -1.0, 0.01].into_iter()),
            Some((-3.0, -1.0))
        );
    }

    #[test]
    fn plot_range_covers_intervals_of_points_without_failures() {
        let plot = LogPlot {
            series: vec![Series {
                label: String::new(),
                color: RED,
                style: SeriesStyle::Markers,
                points: vec![(0.01, 0.0)],
                intervals: vec![(0.01, 0.0, 0.0004)],
            }],
            ..LogPlot::default()
        };
        assert_eq!(plot.positive_points().collect::<Vec<_>>(), [(0.01, 0.0004)]);
    }

    #[test]
    fn circuit_layout_stacks_overlapping_instructions() {
        let diagram = CircuitDiagram {
            code: "bit_flip".into(),
            num_qubits: 3,
            instructions: vec![
                ("H".into(), vec![0]),
                ("CX".into(), vec![0, 2]),
                ("X".into(), vec![1]),
                ("M".into(), vec![9]),
            ],
        };
        let (placed, max_col) = diagram.layout();
        // CX spans wires 0..=2, so the later X on wire 1 lands after it.
        assert_eq!(
            placed.iter().map(|p| p.0).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(max_col, 4);
    }

    fn bell() -> CircuitDiagram {
        CircuitDiagram {
            code: "test".into(),
            num_qubits: 2,
            instructions: vec![("h".into(), vec![0]), ("cnot".into(), vec![0, 1])],
        }
    }

    #[test]
    fn inserting_respects_the_clicked_wire_and_column() {
        let names = |d: &CircuitDiagram| -> Vec<String> {
            d.instructions.iter().map(|i| i.0.clone()).collect()
        };
        let mut d = bell();
        d.insert("x", vec![1], 1); // the CNOT is the first gate on wire 1
        assert_eq!(names(&d), ["h", "x", "cnot"]);
        d.insert("t", vec![0], 1);
        assert_eq!(names(&d), ["t", "h", "x", "cnot"]);
        d.insert("measure", vec![0], 9);
        assert_eq!(names(&d), ["t", "h", "x", "cnot", "measure"]);
        d.remove_qubit();
        assert_eq!(names(&d), ["t", "h", "measure"]);
        d.remove_qubit();
        assert_eq!(d.num_qubits, 1);
    }

    #[test]
    fn clicks_find_the_gate_that_is_drawn_there() {
        let d = bell();
        let size = Size::new(600.0, 300.0);
        let view = CircuitView {
            diagram: &d,
            steps: &[],
            position: 0.0,
            pending: None,
            on_click: |c| c,
        };
        let grid = CircuitGrid::new(2, d.layout().1, size);
        let hit = |col, q| view.click_at(grid.at(col, q), size).unwrap().gate;
        assert_eq!((hit(1, 0), hit(1, 1), hit(2, 1)), (Some(0), None, Some(1)));
        assert_eq!(view.click_at(Point::new(200.0, 5.0), size), None);
    }

    #[test]
    fn playback_interpolates_between_steps() {
        let d = bell();
        let step = |z| TraceStep {
            bloch: vec![[0.0, 0.0, z]; 2],
            outcome: None,
        };
        let steps = [step(1.0), step(0.0), step(-1.0)];
        let at = |position| {
            CircuitView {
                diagram: &d,
                steps: &steps,
                position,
                pending: None,
                on_click: |c| c,
            }
            .bloch(1)
            .unwrap()[2]
        };
        assert_eq!((at(0.0), at(0.5), at(1.5), at(7.0)), (1.0, 0.5, -0.5, -1.0));
    }

    #[test]
    fn bloch_projection_keeps_z_up_and_unit_length() {
        let view = Bloch {
            vector: [0.0, 0.0, 1.0],
            elevation_deg: 0.0,
            azimuth_deg: 0.0,
        };
        let (x, y, _) = view.project([0.0, 0.0, 1.0]);
        assert!(x.abs() < 1e-6 && (y - 1.0).abs() < 1e-6);
        let tilted = Bloch {
            elevation_deg: 30.0,
            azimuth_deg: -60.0,
            ..view
        };
        let (x, y, depth) = tilted.project([1.0, 0.0, 0.0]);
        assert!(((x * x + y * y + depth * depth) - 1.0).abs() < 1e-5);
    }
}
