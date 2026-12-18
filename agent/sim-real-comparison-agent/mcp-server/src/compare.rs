//! Phase-based alignment and signal metrics between a real and a sim episode.

use serde::Serialize;

/// One phase of an episode, in seconds from the episode start.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PhaseSpan {
    pub phase: String,
    pub t0_s: f64,
    pub t1_s: f64,
}

/// A signal sampled over an episode; times increase.
#[derive(Clone, Debug, Default)]
pub struct Series {
    pub t_s: Vec<f64>,
    pub values: Vec<f64>,
}

impl Series {
    /// Linear interpolation, held flat beyond the ends.
    pub fn at(&self, t_s: f64) -> Option<f64> {
        let (first, last) = (*self.t_s.first()?, *self.t_s.last()?);
        if t_s <= first {
            return self.values.first().copied();
        }
        if t_s >= last {
            return self.values.last().copied();
        }
        let upper = self.t_s.partition_point(|&t| t < t_s);
        let (ta, tb) = (self.t_s[upper - 1], self.t_s[upper]);
        let (va, vb) = (self.values[upper - 1], self.values[upper]);
        if tb <= ta {
            return Some(va);
        }
        Some(va + (vb - va) * (t_s - ta) / (tb - ta))
    }
}

/// Phases both episodes have, matched by name in real order.
#[derive(Clone, Debug, Serialize)]
pub struct AlignedPhase {
    pub phase: String,
    pub real_t0_s: f64,
    pub real_t1_s: f64,
    pub sim_t0_s: f64,
    pub sim_t1_s: f64,
    /// Sim duration over real duration; above 1 means sim is slower.
    pub time_scale: f64,
}

pub fn align(real: &[PhaseSpan], sim: &[PhaseSpan]) -> Vec<AlignedPhase> {
    real.iter()
        .filter_map(|r| {
            let s = sim.iter().find(|s| s.phase == r.phase)?;
            let real_duration = r.t1_s - r.t0_s;
            Some(AlignedPhase {
                phase: r.phase.clone(),
                real_t0_s: r.t0_s,
                real_t1_s: r.t1_s,
                sim_t0_s: s.t0_s,
                sim_t1_s: s.t1_s,
                time_scale: if real_duration > 0.0 {
                    (s.t1_s - s.t0_s) / real_duration
                } else {
                    f64::NAN
                },
            })
        })
        .collect()
}

/// Map a sim time onto the real timeline by stretching each common phase.
pub fn sim_to_real_time(aligned: &[AlignedPhase], sim_t_s: f64) -> Option<f64> {
    let phase = aligned
        .iter()
        .find(|p| sim_t_s >= p.sim_t0_s && sim_t_s <= p.sim_t1_s)?;
    let sim_duration = phase.sim_t1_s - phase.sim_t0_s;
    if sim_duration <= 0.0 {
        return Some(phase.real_t0_s);
    }
    let fraction = (sim_t_s - phase.sim_t0_s) / sim_duration;
    Some(phase.real_t0_s + fraction * (phase.real_t1_s - phase.real_t0_s))
}

#[derive(Clone, Debug, Serialize)]
pub struct Metrics {
    pub rmse: f64,
    pub max_abs: f64,
    /// Mean of sim minus real.
    pub bias: f64,
    /// Time of the largest difference, on the real timeline.
    pub worst_real_t_s: f64,
}

/// Compare a signal over one aligned phase at `samples` evenly spaced points of phase progress.
pub fn compare_phase(
    real: &Series,
    sim: &Series,
    phase: &AlignedPhase,
    samples: usize,
) -> Option<Metrics> {
    let samples = samples.max(2);
    let mut squared = 0.0;
    let mut sum = 0.0;
    let mut max_abs = 0.0;
    let mut worst_real_t_s = phase.real_t0_s;
    for index in 0..samples {
        let fraction = index as f64 / (samples - 1) as f64;
        let real_t = phase.real_t0_s + fraction * (phase.real_t1_s - phase.real_t0_s);
        let sim_t = phase.sim_t0_s + fraction * (phase.sim_t1_s - phase.sim_t0_s);
        let difference = sim.at(sim_t)? - real.at(real_t)?;
        squared += difference * difference;
        sum += difference;
        if difference.abs() > max_abs {
            max_abs = difference.abs();
            worst_real_t_s = real_t;
        }
    }
    Some(Metrics {
        rmse: (squared / samples as f64).sqrt(),
        max_abs,
        bias: sum / samples as f64,
        worst_real_t_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(phase: &str, t0_s: f64, t1_s: f64) -> PhaseSpan {
        PhaseSpan {
            phase: phase.to_string(),
            t0_s,
            t1_s,
        }
    }

    #[test]
    fn interpolates_and_clamps() {
        let series = Series {
            t_s: vec![0.0, 1.0, 2.0],
            values: vec![0.0, 10.0, 30.0],
        };
        assert_eq!(series.at(0.5), Some(5.0));
        assert_eq!(series.at(1.5), Some(20.0));
        assert_eq!(series.at(-1.0), Some(0.0));
        assert_eq!(series.at(5.0), Some(30.0));
        assert_eq!(Series::default().at(0.0), None);
    }

    #[test]
    fn aligns_common_phases_in_real_order() {
        let real = [
            span("rest", 0.0, 1.0),
            span("reach", 1.0, 3.0),
            span("grasp", 3.0, 4.0),
        ];
        let sim = [span("rest", 0.0, 0.5), span("reach", 0.5, 4.5)];
        let aligned = align(&real, &sim);
        assert_eq!(aligned.len(), 2);
        assert_eq!(aligned[1].phase, "reach");
        assert_eq!(aligned[1].time_scale, 2.0);
        assert_eq!(sim_to_real_time(&aligned, 2.5), Some(2.0));
        assert_eq!(sim_to_real_time(&aligned, 9.0), None);
    }

    #[test]
    fn time_warped_copy_has_no_error_and_offset_shows_as_bias() {
        let real = Series {
            t_s: (0..=10).map(f64::from).collect(),
            values: (0..=10).map(|t| f64::from(t * t)).collect(),
        };
        // Sim runs at half speed and 3 units higher
        let sim = Series {
            t_s: (0..=20).map(f64::from).collect(),
            values: (0..=20).map(|t| f64::from(t * t) / 4.0 + 3.0).collect(),
        };
        let aligned = align(&[span("reach", 0.0, 10.0)], &[span("reach", 0.0, 20.0)]);
        let metrics = compare_phase(&real, &sim, &aligned[0], 21).unwrap();
        assert!((metrics.bias - 3.0).abs() < 0.3, "{metrics:?}");
        assert!((metrics.rmse - 3.0).abs() < 0.3, "{metrics:?}");
    }
}
