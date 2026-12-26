use mujoco_rs::prelude::*;

use crate::pick_task::PickTask;
use crate::scene::load_model;

#[test]
fn cube_ends_up_in_the_tray() {
    let model = load_model().unwrap();
    let mut data = model.make_data();
    let mut task = PickTask::new(&model, &mut data).unwrap();
    let body = |name| model.name_to_id(MjtObjBase::mjOBJ_BODY, name).unwrap();
    let (cube, tray) = (body("cube"), body("tray"));
    let mut highest: f64 = 0.0;
    while data.time() < task.seconds() {
        task.control(&mut data).unwrap();
        data.step();
        highest = highest.max(data.xpos()[cube][2]);
    }
    let ([x, y, z], [tray_x, tray_y, _]) = (data.xpos()[cube], data.xpos()[tray]);
    assert!(highest > 0.15, "The cube was only lifted to {highest}");
    assert!(
        (x - tray_x).abs() < 0.03 && (y - tray_y).abs() < 0.03,
        "The cube is at {x}, {y}"
    );
    // The tray's base is 8 mm thick and the cube's centre is 20 mm above its bottom.
    assert!((z - 0.028).abs() < 0.002, "The cube is at height {z}");
}
