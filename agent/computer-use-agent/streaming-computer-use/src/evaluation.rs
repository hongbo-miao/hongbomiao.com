use anyhow::{Result, ensure};

use crate::click::median_ms;
use crate::live_test::{self, StepResult};
use crate::model_test::{self, ModelResult};
use crate::vision_model::VisionModel;

/// The speedups that can be turned on and off.
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Options {
    /// Look at the screen all the time, also while the mouse moves
    pub watch_while_moving: bool,
    /// Do not let the model write what can only come next
    pub skip_certain_text: bool,
    /// Start moving to the corner of the box while the model writes the rest
    pub move_early: bool,
}

pub const EVERYTHING: Options = Options {
    watch_while_moving: true,
    skip_certain_text: true,
    move_early: true,
};

const WATCH: Options = Options {
    watch_while_moving: true,
    skip_certain_text: false,
    move_early: false,
};

/// To try an idea, add an option above and a line here. The others are compared with the first one.
const EXPERIMENTS: [(&str, Options); 5] = [
    ("watch", WATCH),
    (
        "wait",
        Options {
            watch_while_moving: false,
            ..WATCH
        },
    ),
    (
        "skip-certain-text",
        Options {
            skip_certain_text: true,
            ..WATCH
        },
    ),
    (
        "move-early",
        Options {
            move_early: true,
            ..WATCH
        },
    ),
    ("everything", EVERYTHING),
];
// Taking turns spreads a slow moment of the computer over all experiments
const ROUND_COUNT: u64 = 2;

/// Run the experiments with the given names, or all of them, on the same squares.
pub fn run(model: &mut VisionModel, names: &[String]) -> Result<()> {
    for name in names {
        ensure!(
            EXPERIMENTS.iter().any(|(known, _)| known == name),
            "unknown experiment {name}, choose from: {}",
            EXPERIMENTS.map(|(known, _)| known).join(", ")
        );
    }
    let experiments: Vec<_> = EXPERIMENTS
        .into_iter()
        .enumerate()
        .filter(|(index, (name, _))| {
            *index == 0 || names.is_empty() || names.iter().any(|wanted| wanted == name)
        })
        .map(|(_, experiment)| experiment)
        .collect();

    evaluate_model(model, &experiments)?;
    evaluate_live(model, &experiments)
}

fn evaluate_model(model: &mut VisionModel, experiments: &[(&str, Options)]) -> Result<()> {
    println!("The model alone, on every position of the square:\n");
    println!(
        "| Experiment | Look | Read | Write | Total | Hits | Median distance from the middle |"
    );
    println!("| --- | --- | --- | --- | --- | --- | --- |");
    let mut tested_options = vec![];
    for (name, options) in experiments {
        // The other options do not change what the model does
        if tested_options.contains(&options.skip_certain_text) {
            continue;
        }
        tested_options.push(options.skip_certain_text);
        let ModelResult {
            looks,
            reads,
            writes,
            totals,
            mut distances,
            hit_count,
        } = model_test::run(model, *options)?;
        distances.sort_by(f64::total_cmp);
        println!(
            "| {name} | {:.0} ms | {:.0} ms | {:.0} ms | {:.0} ms | {hit_count}/{} | {:.1} px |",
            median_ms(looks),
            median_ms(reads),
            median_ms(writes),
            median_ms(totals),
            distances.len(),
            distances[distances.len() / 2],
        );
    }
    Ok(())
}

fn evaluate_live(model: &mut VisionModel, experiments: &[(&str, Options)]) -> Result<()> {
    let mut results: Vec<Vec<StepResult>> = experiments.iter().map(|_| vec![]).collect();
    for round in 0..ROUND_COUNT {
        for ((_, options), results) in experiments.iter().zip(&mut results) {
            results.extend(live_test::run(model, *options, round)?);
        }
    }

    println!("\nClicking a moving square, over the simulated network:\n");
    println!("| Experiment | Square moves to click | Compared | Clicks on the old place | Hits |");
    println!("| --- | --- | --- | --- | --- |");
    let mut baseline = None;
    for ((name, _), results) in experiments.iter().zip(results) {
        let elapsed = median_ms(results.iter().map(|result| result.elapsed).collect());
        println!(
            "| {name} | {elapsed:.0} ms | {:+.0} ms | {} | {}/{} |",
            elapsed - *baseline.get_or_insert(elapsed),
            results
                .iter()
                .map(|result| result.old_place_click_count)
                .sum::<usize>(),
            results.iter().filter(|result| result.is_hit).count(),
            results.len(),
        );
    }
    println!(
        "\nA change on the screen reaches the model side in {:.0} ms.",
        median_ms(live_test::measure_video_delay()?)
    );
    Ok(())
}
