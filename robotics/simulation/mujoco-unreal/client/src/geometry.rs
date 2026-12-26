//! Turns MuJoCo geoms into triangles, so the renderer needs no other shape.

use std::f64::consts::{FRAC_PI_2, TAU};

use anyhow::{Result, bail};
use mujoco_rs::prelude::*;

/// Position, then normal.
pub type Vertex = [f32; 6];

const SEGMENTS: usize = 48;
/// In metres, for planes that MuJoCo treats as infinite.
const PLANE_HALF_SIZE: f64 = 20.0;

pub fn geom_triangles(model: &MjModel, geom: usize) -> Result<Vec<Vertex>> {
    let size = model.geom_size()[geom];
    Ok(match model.geom_type()[geom] {
        MjtGeomBase::mjGEOM_PLANE => {
            let half_size = |s: f64| if s > 0.0 { s } else { PLANE_HALF_SIZE };
            let mut sides = cuboid([half_size(size[0]), half_size(size[1]), 0.0]);
            sides.retain(|vertex| vertex[5] > 0.0);
            sides
        }
        MjtGeomBase::mjGEOM_BOX => cuboid(size),
        MjtGeomBase::mjGEOM_SPHERE => capsule(size[0], 0.0),
        MjtGeomBase::mjGEOM_CAPSULE => capsule(size[0], size[1]),
        MjtGeomBase::mjGEOM_CYLINDER => cylinder(size[0], size[1]),
        MjtGeomBase::mjGEOM_ELLIPSOID => ellipsoid(size),
        MjtGeomBase::mjGEOM_MESH => mesh(model, model.geom_dataid()[geom] as usize),
        kind => bail!("Unsupported geom type {kind:?}"),
    })
}

fn cuboid(half_size: [f64; 3]) -> Vec<Vertex> {
    let mut vertices = Vec::with_capacity(36);
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            // The order that makes each triangle counter-clockwise from outside
            for (u, v) in [
                (-1.0, -1.0),
                (1.0, -1.0),
                (1.0, 1.0),
                (-1.0, -1.0),
                (1.0, 1.0),
                (-1.0, 1.0),
            ] {
                let mut corner = [0.0; 3];
                corner[axis] = sign;
                corner[(axis + 1) % 3] = u * sign;
                corner[(axis + 2) % 3] = v;
                let mut vertex = [0.0; 6];
                for i in 0..3 {
                    vertex[i] = (corner[i] * half_size[i]) as f32;
                }
                vertex[3 + axis] = sign as f32;
                vertices.push(vertex);
            }
        }
    }
    vertices
}

/// Spins a bottom-to-top profile of (radius, z, normal radius, normal z) around z.
fn revolve(profile: &[[f64; 4]]) -> Vec<Vertex> {
    let vertex = |[radius, z, normal_radius, normal_z]: [f64; 4], segment: usize| {
        let (sin, cos) = (TAU * segment as f64 / SEGMENTS as f64).sin_cos();
        [
            radius * cos,
            radius * sin,
            z,
            normal_radius * cos,
            normal_radius * sin,
            normal_z,
        ]
        .map(|value| value as f32)
    };
    let mut vertices = Vec::new();
    for pair in profile.windows(2) {
        for segment in 0..SEGMENTS {
            let a = vertex(pair[0], segment);
            let b = vertex(pair[0], segment + 1);
            let c = vertex(pair[1], segment + 1);
            let d = vertex(pair[1], segment);
            vertices.extend([a, b, c, a, c, d]);
        }
    }
    vertices
}

fn capsule(radius: f64, half_length: f64) -> Vec<Vertex> {
    let steps = SEGMENTS / 4;
    // Both hemispheres have the equator, which forms the straight side.
    let profile: Vec<_> = [(-1.0, -half_length), (0.0, half_length)]
        .into_iter()
        .flat_map(|(start, offset)| {
            (0..=steps).map(move |i| {
                let (sin, cos) = (FRAC_PI_2 * (start + i as f64 / steps as f64)).sin_cos();
                [radius * cos, radius * sin + offset, cos, sin]
            })
        })
        .collect();
    revolve(&profile)
}

fn cylinder(r: f64, h: f64) -> Vec<Vertex> {
    [
        [[0.0, -h, 0.0, -1.0], [r, -h, 0.0, -1.0]],
        [[r, -h, 1.0, 0.0], [r, h, 1.0, 0.0]],
        [[r, h, 0.0, 1.0], [0.0, h, 0.0, 1.0]],
    ]
    .iter()
    .flat_map(|profile| revolve(profile))
    .collect()
}

fn ellipsoid(radii: [f64; 3]) -> Vec<Vertex> {
    let mut vertices = capsule(1.0, 0.0);
    for vertex in &mut vertices {
        for i in 0..3 {
            vertex[i] *= radii[i] as f32;
            vertex[3 + i] /= radii[i] as f32;
        }
        let length = vertex[3..].iter().map(|n| n * n).sum::<f32>().sqrt();
        vertex[3..].iter_mut().for_each(|n| *n /= length);
    }
    vertices
}

fn mesh(model: &MjModel, id: usize) -> Vec<Vertex> {
    let first_face = model.mesh_faceadr()[id] as usize;
    let faces = first_face..first_face + model.mesh_facenum()[id] as usize;
    let first_vertex = model.mesh_vertadr()[id];
    let first_normal = model.mesh_normaladr()[id];
    model.mesh_face()[faces.clone()]
        .iter()
        .flatten()
        .zip(model.mesh_facenormal()[faces].iter().flatten())
        .map(|(vertex, normal)| {
            let [x, y, z] = model.mesh_vert()[(first_vertex + vertex) as usize];
            let [nx, ny, nz] = model.mesh_normal()[(first_normal + normal) as usize];
            [x, y, z, nx, ny, nz]
        })
        .collect()
}
