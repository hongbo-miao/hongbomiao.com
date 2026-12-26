//! Moves the cube to the tray along fixed waypoints. The cube's position comes from the
//! simulation, not from the images.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

use anyhow::{Context, Result};
use mujoco_rs::prelude::*;
use nalgebra::{Matrix6, Rotation3, SMatrix, Vector3, Vector6};

use crate::scene::GRASP_SITE;

const ARM_JOINTS: usize = 7;
const GRIPPER_ACTUATOR: usize = 7;
const GRIPPER_OPEN: f64 = 255.0;
const GRIPPER_CLOSED: f64 = 0.0;
/// Arm joints, then both fingers.
const HOME: [f64; 9] = [
    0.0, 0.0, 0.0, -FRAC_PI_2, 0.0, FRAC_PI_2, -FRAC_PI_4, 0.04, 0.04,
];
/// Keeps the solution stable near singular poses.
const DAMPING: f64 = 1e-4;

struct Waypoint {
    seconds: f64,
    position: Vector3<f64>,
    gripper: f64,
}

pub struct PickTask<'a> {
    /// Holds the commanded joint angles, so that solving does not disturb the simulation.
    planner: MjData<&'a MjModel>,
    site: usize,
    start: Vector3<f64>,
    rotation: Rotation3<f64>,
    waypoints: Vec<Waypoint>,
}

impl<'a> PickTask<'a> {
    /// Also moves the robot to its home pose.
    pub fn new(model: &'a MjModel, data: &mut MjData<&'a MjModel>) -> Result<Self> {
        let site = model
            .name_to_id(MjtObjBase::mjOBJ_SITE, GRASP_SITE)
            .context("No grasp site")?;
        let body_position = |data: &MjData<&MjModel>, name| -> Result<Vector3<f64>> {
            let id = model
                .name_to_id(MjtObjBase::mjOBJ_BODY, name)
                .with_context(|| format!("No {name}"))?;
            Ok(data.xpos()[id].into())
        };
        data.qpos_mut()[..HOME.len()].copy_from_slice(&HOME);
        data.forward();
        let cube = body_position(data, "cube")?;
        let tray = body_position(data, "tray")?;

        let mut planner = model.make_data();
        planner.qpos_mut()[..HOME.len()].copy_from_slice(&HOME);
        planner.forward();
        let (start, rotation) = site_pose(&planner, site);

        let above = |position: Vector3<f64>, height| Vector3::new(position.x, position.y, height);
        let waypoint = |seconds, position, gripper| Waypoint {
            seconds,
            position,
            gripper,
        };
        let waypoints = vec![
            waypoint(1.5, above(cube, 0.15), GRIPPER_OPEN),
            waypoint(1.0, cube, GRIPPER_OPEN),
            waypoint(0.5, cube, GRIPPER_CLOSED),
            waypoint(1.0, above(cube, 0.2), GRIPPER_CLOSED),
            waypoint(1.5, above(tray, 0.2), GRIPPER_CLOSED),
            waypoint(1.0, above(tray, 0.035), GRIPPER_CLOSED),
            waypoint(0.5, above(tray, 0.035), GRIPPER_OPEN),
            waypoint(1.0, above(tray, 0.2), GRIPPER_OPEN),
        ];
        Ok(Self {
            planner,
            site,
            start,
            rotation,
            waypoints,
        })
    }

    pub fn seconds(&self) -> f64 {
        self.waypoints.iter().map(|waypoint| waypoint.seconds).sum()
    }

    /// Call once before every simulation step.
    pub fn control(&mut self, data: &mut MjData<&MjModel>) -> Result<()> {
        let (target, gripper) = self.target(data.time());
        self.solve(target)?;
        data.ctrl_mut()[..ARM_JOINTS].copy_from_slice(&self.planner.qpos()[..ARM_JOINTS]);
        data.ctrl_mut()[GRIPPER_ACTUATOR] = gripper;
        // The real robot compensates gravity itself.
        let bias: [f64; ARM_JOINTS] = data.qfrc_bias()[..ARM_JOINTS].try_into()?;
        data.qfrc_applied_mut()[..ARM_JOINTS].copy_from_slice(&bias);
        Ok(())
    }

    fn target(&self, time: f64) -> (Vector3<f64>, f64) {
        let (mut from, mut begin) = (self.start, 0.0);
        for waypoint in &self.waypoints {
            if time < begin + waypoint.seconds {
                let t = (time - begin) / waypoint.seconds;
                // Starts and stops smoothly
                let t = t * t * (3.0 - 2.0 * t);
                return (from.lerp(&waypoint.position, t), waypoint.gripper);
            }
            begin += waypoint.seconds;
            from = waypoint.position;
        }
        (from, GRIPPER_OPEN)
    }

    /// One step of damped least-squares inverse kinematics.
    fn solve(&mut self, target: Vector3<f64>) -> Result<()> {
        let (position, rotation) = site_pose(&self.planner, self.site);
        let turn = (self.rotation * rotation.inverse()).scaled_axis();
        let mut error = Vector6::zeros();
        error.fixed_rows_mut::<3>(0).copy_from(&(target - position));
        error.fixed_rows_mut::<3>(3).copy_from(&turn);

        let (linear, angular) = self.planner.jac_site(true, true, self.site);
        let columns = linear.len() / 3;
        let jacobian = SMatrix::<f64, 6, ARM_JOINTS>::from_fn(|row, column| {
            if row < 3 {
                linear[row * columns + column]
            } else {
                angular[(row - 3) * columns + column]
            }
        });
        let system = jacobian * jacobian.transpose() + Matrix6::identity() * DAMPING;
        let change = jacobian.transpose()
            * system
                .cholesky()
                .context("Inverse kinematics failed")?
                .solve(&error);
        for (joint, change) in self.planner.qpos_mut().iter_mut().zip(change.iter()) {
            *joint += change;
        }
        self.planner.forward();
        Ok(())
    }
}

fn site_pose(data: &MjData<&MjModel>, site: usize) -> (Vector3<f64>, Rotation3<f64>) {
    let rotation = SMatrix::<f64, 3, 3>::from_row_slice(&data.site_xmat()[site]);
    (
        data.site_xpos()[site].into(),
        Rotation3::from_matrix_unchecked(rotation),
    )
}
