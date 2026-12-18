//! Draw a real and a sim signal on one chart and rasterize it to PNG.

use std::fmt::Write as _;
use std::sync::OnceLock;

use anyhow::{Context, Result};
use resvg::{tiny_skia, usvg};

use crate::compare::AlignedPhase;

const WIDTH: f64 = 960.0;
const HEIGHT: f64 = 440.0;
const LEFT: f64 = 70.0;
const RIGHT: f64 = 24.0;
const TOP: f64 = 84.0;
const BOTTOM: f64 = 52.0;
const REAL_COLOR: &str = "#2563eb";
const SIM_COLOR: &str = "#ea580c";

pub struct Overlay<'a> {
    pub title: &'a str,
    pub y_label: &'a str,
    /// (real time, value) points
    pub real: &'a [(f64, f64)],
    /// (sim time mapped onto the real timeline, value) points
    pub sim: &'a [(f64, f64)],
    pub phases: &'a [AlignedPhase],
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn nice_ticks(low: f64, high: f64, count: usize) -> Vec<f64> {
    let span = (high - low).max(1e-9);
    let raw = span / count as f64;
    let magnitude = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0]
        .iter()
        .map(|m| m * magnitude)
        .find(|s| *s >= raw)
        .unwrap_or(raw);
    let mut tick = (low / step).ceil() * step;
    let mut ticks = Vec::new();
    while tick <= high + 1e-9 {
        ticks.push(tick);
        tick += step;
    }
    ticks
}

pub fn svg(overlay: &Overlay) -> String {
    let points = overlay.real.iter().chain(overlay.sim);
    let (mut x_min, mut x_max, mut y_min, mut y_max) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for (x, y) in points {
        x_min = x_min.min(*x);
        x_max = x_max.max(*x);
        y_min = y_min.min(*y);
        y_max = y_max.max(*y);
    }
    if x_min > x_max {
        (x_min, x_max, y_min, y_max) = (0.0, 1.0, 0.0, 1.0);
    }
    let y_pad = ((y_max - y_min) * 0.08).max(1.0);
    let (y_min, y_max) = (y_min - y_pad, y_max + y_pad);
    let plot_width = WIDTH - LEFT - RIGHT;
    let plot_height = HEIGHT - TOP - BOTTOM;
    let sx = |x: f64| LEFT + (x - x_min) / (x_max - x_min).max(1e-9) * plot_width;
    let sy = |y: f64| TOP + (1.0 - (y - y_min) / (y_max - y_min)) * plot_height;

    let mut out = String::new();
    let _ = write!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" font-family="DejaVu Sans, sans-serif" font-size="12">"#
    );
    let _ = write!(
        out,
        r##"<rect width="100%" height="100%" fill="#ffffff"/>"##
    );
    let _ = write!(
        out,
        r##"<text x="{LEFT}" y="22" font-size="15" fill="#111827">{}</text>"##,
        escape(overlay.title)
    );

    for tick in nice_ticks(y_min, y_max, 6) {
        let y = sy(tick);
        let _ = write!(
            out,
            r##"<line x1="{LEFT}" x2="{}" y1="{y:.1}" y2="{y:.1}" stroke="#e5e7eb"/><text x="{}" y="{:.1}" text-anchor="end" fill="#4b5563">{tick}</text>"##,
            WIDTH - RIGHT,
            LEFT - 8.0,
            y + 4.0
        );
    }
    for tick in nice_ticks(x_min, x_max, 8) {
        let x = sx(tick);
        let _ = write!(
            out,
            r##"<text x="{x:.1}" y="{}" text-anchor="middle" fill="#4b5563">{tick}</text>"##,
            HEIGHT - BOTTOM + 18.0
        );
    }
    let _ = write!(
        out,
        r##"<text x="{}" y="{}" text-anchor="middle" fill="#374151">real episode time (s)</text>"##,
        LEFT + plot_width / 2.0,
        HEIGHT - 10.0
    );
    let _ = write!(
        out,
        r##"<text transform="translate(16 {}) rotate(-90)" text-anchor="middle" fill="#374151">{}</text>"##,
        TOP + plot_height / 2.0,
        escape(overlay.y_label)
    );

    for phase in overlay.phases {
        let x = sx(phase.real_t0_s);
        let _ = write!(
            out,
            r##"<line x1="{x:.1}" x2="{x:.1}" y1="{TOP}" y2="{}" stroke="#9ca3af" stroke-dasharray="4 4"/><text x="{:.1}" y="{}" fill="#6b7280">{}</text>"##,
            TOP + plot_height,
            x + 4.0,
            TOP - 6.0,
            escape(&phase.phase)
        );
    }

    for (points, color) in [(overlay.real, REAL_COLOR), (overlay.sim, SIM_COLOR)] {
        if points.is_empty() {
            continue;
        }
        let path: Vec<String> = points
            .iter()
            .map(|(x, y)| format!("{:.1},{:.1}", sx(*x), sy(*y)))
            .collect();
        let _ = write!(
            out,
            r#"<polyline fill="none" stroke="{color}" stroke-width="2" points="{}"/>"#,
            path.join(" ")
        );
    }

    let legend_x = WIDTH - RIGHT - 230.0;
    for (index, (label, color)) in [
        ("real", REAL_COLOR),
        ("sim, time-warped by phase", SIM_COLOR),
    ]
    .iter()
    .enumerate()
    {
        let y = 38.0 + index as f64 * 16.0;
        let _ = write!(
            out,
            r##"<line x1="{legend_x}" x2="{}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="3"/><text x="{}" y="{}" fill="#111827">{label}</text>"##,
            legend_x + 22.0,
            legend_x + 28.0,
            y + 4.0
        );
    }
    out.push_str("</svg>");
    out
}

fn font_resolver() -> &'static usvg::FontdbResolver {
    // Loads the system fonts once, the first time a chart has text
    static FONTS: OnceLock<usvg::FontdbResolver> = OnceLock::new();
    FONTS.get_or_init(usvg::FontdbResolver::system)
}

pub fn png(svg: &str) -> Result<Vec<u8>> {
    let resolvers = usvg::Resolvers {
        font: font_resolver(),
        ..usvg::Resolvers::default()
    };
    let tree = usvg::Tree::from_str(svg, &usvg::Options::default(), &resolvers)
        .context("parse chart SVG")?;
    let size = tree.size().to_int_size();
    let mut pixmap =
        tiny_skia::Pixmap::new(size.width(), size.height()).context("allocate chart image")?;
    resvg::render(&tree, tiny_skia::Transform::default(), &mut pixmap.as_mut());
    pixmap.encode_png().context("encode chart PNG")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_are_round_numbers() {
        assert_eq!(
            nice_ticks(0.0, 10.0, 5),
            vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
        );
    }

    #[test]
    fn renders_a_png() {
        let phases = [AlignedPhase {
            phase: "reach".to_string(),
            real_t0_s: 1.0,
            real_t1_s: 2.0,
            sim_t0_s: 1.0,
            sim_t1_s: 3.0,
            time_scale: 2.0,
        }];
        let chart = svg(&Overlay {
            title: "shoulder_lift_deg <real> & sim",
            y_label: "deg",
            real: &[(0.0, 1.0), (1.0, 2.0), (2.0, 0.5)],
            sim: &[(0.0, 1.5), (2.0, 1.0)],
            phases: &phases,
        });
        assert!(chart.contains("&lt;real&gt; &amp; sim"));
        let image = png(&chart).unwrap();
        assert_eq!(&image[1..4], b"PNG");
    }
}
