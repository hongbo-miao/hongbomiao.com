use std::iter;

use anyhow::{Result, ensure};

use crate::click::{median_ms, square_instructions};
use crate::form_test::{self, FormResult};
use crate::live_test::{self, StepResult};
use crate::model_test::{self, ModelResult};
use crate::vision_model::VisionModel;

/// The speedups for clicking a square.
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

/// The speedups for filling in a form.
#[derive(Clone, Copy)]
pub struct FormOptions {
    /// Look once and write all the actions, instead of looking again after every action
    pub several_actions: bool,
    /// Tell the model what is on the screen, so that it answers with a number instead of a place
    pub control_list: bool,
}

/// To try an idea, add an option above and a line here. The others are compared with the first one.
const SQUARE_EXPERIMENTS: [(&str, Options); 5] = [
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

const FORM_EXPERIMENTS: [(&str, FormOptions); 4] = [
    (
        "one-action",
        FormOptions {
            several_actions: false,
            control_list: false,
        },
    ),
    (
        "control-list",
        FormOptions {
            several_actions: false,
            control_list: true,
        },
    ),
    (
        "several-actions",
        FormOptions {
            several_actions: true,
            control_list: false,
        },
    ),
    (
        "several-actions-with-list",
        FormOptions {
            several_actions: true,
            control_list: true,
        },
    ),
];

// Taking turns spreads a slow moment of the computer over all experiments
const ROUND_COUNT: u64 = 2;

const FORM_COUNT: u64 = 20;

/// The chosen experiments of one task, always with the first one to compare with.
fn choose<T: Copy>(
    task: &str,
    experiments: &[(&'static str, T)],
    names: &[String],
) -> Vec<(&'static str, T)> {
    let is_chosen = |name: &str| names.iter().any(|wanted| wanted == name);
    if names.is_empty() || is_chosen(task) {
        return experiments.to_vec();
    }
    if !experiments.iter().any(|(name, _)| is_chosen(name)) {
        return vec![];
    }
    let (first, others) = experiments.split_at(1);
    let others = others.iter().filter(|(name, _)| is_chosen(name));
    first.iter().chain(others).copied().collect()
}

/// Run the tasks or experiments with the given names, or everything.
pub fn run(model: &mut VisionModel, names: &[String]) -> Result<()> {
    let known_names: Vec<_> = iter::once("square")
        .chain(SQUARE_EXPERIMENTS.map(|(name, _)| name))
        .chain(iter::once("form"))
        .chain(FORM_EXPERIMENTS.map(|(name, _)| name))
        .collect();
    for name in names {
        ensure!(
            known_names.contains(&name.as_str()),
            "unknown name {name}, choose from: {}",
            known_names.join(", ")
        );
    }

    let square_experiments = choose("square", &SQUARE_EXPERIMENTS, names);
    if !square_experiments.is_empty() {
        model.read_instructions(&square_instructions())?;
        evaluate_model(model, &square_experiments)?;
        evaluate_live(model, &square_experiments)?;
    }
    let form_experiments = choose("form", &FORM_EXPERIMENTS, names);
    if !form_experiments.is_empty() {
        model.read_instructions(form_test::INSTRUCTIONS)?;
        evaluate_form(model, &form_experiments)?;
    }
    Ok(())
}

fn evaluate_form(model: &mut VisionModel, experiments: &[(&str, FormOptions)]) -> Result<()> {
    let mut results: Vec<Vec<FormResult>> = experiments.iter().map(|_| vec![]).collect();
    for seed in 0..FORM_COUNT {
        for ((_, options), results) in experiments.iter().zip(&mut results) {
            results.push(form_test::run(model, *options, seed)?);
        }
    }

    println!("\nFilling in a form, over the simulated network:\n");
    println!("| Experiment | Correct forms | Time per form | Compared | Looks |");
    println!("| --- | --- | --- | --- | --- |");
    let mut baseline = None;
    for ((name, _), results) in experiments.iter().zip(results) {
        let elapsed = median_ms(results.iter().map(|result| result.elapsed).collect());
        let mut look_counts: Vec<_> = results.iter().map(|result| result.look_count).collect();
        look_counts.sort_unstable();
        println!(
            "| {name} | {}/{} | {elapsed:.0} ms | {:+.0} ms | {} |",
            results.iter().filter(|result| result.is_correct).count(),
            results.len(),
            elapsed - *baseline.get_or_insert(elapsed),
            look_counts[look_counts.len() / 2],
        );
    }
    Ok(())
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
