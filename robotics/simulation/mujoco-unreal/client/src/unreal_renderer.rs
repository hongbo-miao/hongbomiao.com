//! Sends the MuJoCo state to Unreal and receives camera images of exactly that state.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::thread::sleep;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use image::RgbImage;
use mujoco_rs::prelude::*;
use nalgebra::{Matrix3, Rotation3, UnitQuaternion};
use serde_json::json;

use crate::geometry::{Vertex, geom_triangles};

const SCENE: u32 = 1;
const RENDER: u32 = 2;
const SCENE_READY: u32 = 3;
const IMAGES: u32 = 4;
const STAMP_SIZE: usize = 16;
/// MuJoCo's own viewer shows geom groups 0 to 2 by default.
const VISIBLE_GROUPS: i32 = 3;

pub struct Camera {
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
}

impl Camera {
    /// Bytes per image, with 4 per pixel.
    fn size(&self) -> usize {
        self.width as usize * self.height as usize * 4
    }
}

pub struct UnrealRenderer {
    stream: TcpStream,
    cameras: Vec<(usize, Camera)>,
    geoms: Vec<usize>,
    frame: u64,
}

impl UnrealRenderer {
    /// Waits until the renderer has started.
    pub fn connect(
        port: u16,
        timeout: Duration,
        model: &MjModel,
        cameras: Vec<Camera>,
    ) -> Result<Self> {
        let deadline = Instant::now() + timeout;
        let stream = loop {
            match TcpStream::connect((Ipv4Addr::LOCALHOST, port)) {
                Err(error)
                    if error.kind() == ErrorKind::ConnectionRefused
                        && Instant::now() < deadline =>
                {
                    sleep(Duration::from_millis(500));
                }
                result => break result.context("Cannot connect to the Unreal renderer")?,
            }
        };
        stream.set_nodelay(true)?;
        let cameras = cameras
            .into_iter()
            .map(|camera| {
                let id = model
                    .name_to_id(MjtObjBase::mjOBJ_CAMERA, camera.name)
                    .with_context(|| format!("The scene has no camera named {}", camera.name))?;
                Ok((id, camera))
            })
            .collect::<Result<_>>()?;
        let geoms = (0..model.geom_type().len())
            .filter(|&geom| {
                model.geom_group()[geom] < VISIBLE_GROUPS && color(model, geom)[3] > 0.0
            })
            .collect();
        let mut renderer = Self {
            stream,
            cameras,
            geoms,
            frame: 0,
        };
        renderer.send_scene(model)?;
        Ok(renderer)
    }

    fn send_scene(&mut self, model: &MjModel) -> Result<()> {
        let mut meshes: Vec<Vec<Vertex>> = Vec::new();
        let mut shared_meshes = HashMap::new();
        let mut geoms = Vec::new();
        for &geom in &self.geoms {
            let mesh_id = model.geom_dataid()[geom];
            let index = match shared_meshes.get(&mesh_id) {
                Some(&index) => index,
                None => {
                    meshes.push(geom_triangles(model, geom)?);
                    if mesh_id >= 0 {
                        shared_meshes.insert(mesh_id, meshes.len() - 1);
                    }
                    meshes.len() - 1
                }
            };
            geoms.push(json!({"mesh": index, "color": color(model, geom)[..3]}));
        }
        let cameras: Vec<_> = self
            .cameras
            .iter()
            .map(|(id, camera)| {
                json!({"width": camera.width, "height": camera.height, "fovy": model.cam_fovy()[*id]})
            })
            .collect();
        let vertex_counts: Vec<_> = meshes
            .iter()
            .map(|mesh| json!({"vertex_count": mesh.len()}))
            .collect();
        let scene =
            json!({"meshes": vertex_counts, "geoms": geoms, "cameras": cameras}).to_string();

        let mut payload = (scene.len() as u32).to_le_bytes().to_vec();
        payload.extend(scene.as_bytes());
        payload.extend(
            meshes
                .iter()
                .flatten()
                .flatten()
                .flat_map(|value| value.to_le_bytes()),
        );
        self.send(SCENE, &payload)?;
        self.receive(SCENE_READY, 0)?;
        Ok(())
    }

    /// Returns an image per camera, in the order given to `connect`.
    pub fn render(&mut self, data: &MjData<&MjModel>) -> Result<Vec<RgbImage>> {
        self.frame += 1;
        let mut payload = self.frame.to_le_bytes().to_vec();
        payload.extend(data.time().to_le_bytes());
        for &geom in &self.geoms {
            append_pose(
                &mut payload,
                &data.geom_xpos()[geom],
                &data.geom_xmat()[geom],
            );
        }
        for (id, _) in &self.cameras {
            append_pose(&mut payload, &data.cam_xpos()[*id], &data.cam_xmat()[*id]);
        }
        self.send(RENDER, &payload)?;

        let image_sizes = self.cameras.iter().map(|(_, camera)| camera.size());
        let reply = self.receive(IMAGES, STAMP_SIZE + image_sizes.sum::<usize>())?;
        let (stamp, mut pixels) = reply.split_at(STAMP_SIZE);
        ensure!(
            stamp == &payload[..STAMP_SIZE],
            "The images belong to a different frame"
        );
        self.cameras
            .iter()
            .map(|(_, camera)| {
                let (bgra, rest) = pixels.split_at(camera.size());
                pixels = rest;
                let rgb = bgra
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|p| [p[2], p[1], p[0]])
                    .collect();
                RgbImage::from_raw(camera.width, camera.height, rgb)
                    .context("An image has the wrong size")
            })
            .collect()
    }

    fn send(&mut self, kind: u32, payload: &[u8]) -> Result<()> {
        self.stream.write_all(&kind.to_le_bytes())?;
        self.stream
            .write_all(&(payload.len() as u32).to_le_bytes())?;
        self.stream.write_all(payload)?;
        Ok(())
    }

    fn receive(&mut self, expected_kind: u32, expected_size: usize) -> Result<Vec<u8>> {
        let mut read_u32 = || -> Result<u32> {
            let mut bytes = [0; 4];
            self.stream
                .read_exact(&mut bytes)
                .context("The renderer closed the connection")?;
            Ok(u32::from_le_bytes(bytes))
        };
        let (kind, size) = (read_u32()?, read_u32()?);
        ensure!(
            kind == expected_kind && size as usize == expected_size,
            "Expected message {expected_kind} with {expected_size} bytes, got {kind} with {size}"
        );
        let mut payload = vec![0; expected_size];
        self.stream.read_exact(&mut payload)?;
        Ok(payload)
    }
}

fn color(model: &MjModel, geom: usize) -> [f32; 4] {
    match usize::try_from(model.geom_matid()[geom]) {
        Ok(material) => model.mat_rgba()[material],
        Err(_) => model.geom_rgba()[geom],
    }
}

fn append_pose(payload: &mut Vec<u8>, position: &[f64; 3], rotation: &[f64; 9]) {
    let rotation = Rotation3::from_matrix_unchecked(Matrix3::from_row_slice(rotation));
    let q = UnitQuaternion::from_rotation_matrix(&rotation);
    for value in position.iter().chain(&[q.w, q.i, q.j, q.k]) {
        payload.extend((*value as f32).to_le_bytes());
    }
}
