//! Sends the MuJoCo state to Unreal and receives camera images of exactly that state.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::thread::sleep;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use capnp::message::{Builder, HeapAllocator, Reader, ReaderOptions};
use capnp::serialize::{self, OwnedSegments};
use image::{ImageBuffer, Luma, RgbImage};
use mujoco_rs::prelude::*;
use nalgebra::{Matrix3, Rotation3, UnitQuaternion};

use crate::geometry::{Vertex, geom_triangles};
use crate::renderer_capnp::{message, pose};

/// More than a reply needs for anything but pixels.
const REPLY_OVERHEAD: usize = 1024;
/// MuJoCo's own viewer shows geom groups 0 to 2 by default.
const VISIBLE_GROUPS: i32 = 3;

#[derive(Clone)]
pub struct Camera {
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    pub depth: bool,
}

/// Millimetres along the viewing direction, or 0 where nothing is in range.
pub type DepthImage = ImageBuffer<Luma<u16>, Vec<u16>>;

pub struct CameraImage {
    pub color: RgbImage,
    pub depth: Option<DepthImage>,
}

impl Camera {
    /// Bytes per image, with 4 per pixel.
    fn color_size(&self) -> usize {
        self.width as usize * self.height as usize * 4
    }

    /// Bytes per depth image, with 2 per pixel.
    fn depth_size(&self) -> usize {
        if self.depth { self.color_size() / 2 } else { 0 }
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
            geoms.push((index, color(model, geom)));
        }

        let mut message = Builder::new_default();
        let mut scene = message.init_root::<message::Builder>().init_scene();
        let mut mesh_list = scene.reborrow().init_meshes(meshes.len() as u32);
        for (index, mesh) in meshes.iter().enumerate() {
            let values = mesh.as_flattened();
            let mut vertices = mesh_list
                .reborrow()
                .get(index as u32)
                .init_vertices(values.len() as u32);
            for (index, value) in values.iter().enumerate() {
                vertices.set(index as u32, *value);
            }
        }
        let mut geom_list = scene.reborrow().init_geoms(geoms.len() as u32);
        for (index, (mesh, [red, green, blue, _])) in geoms.into_iter().enumerate() {
            let mut geom = geom_list.reborrow().get(index as u32);
            geom.set_mesh(mesh as u32);
            geom.set_red(red);
            geom.set_green(green);
            geom.set_blue(blue);
        }
        let mut camera_list = scene.init_cameras(self.cameras.len() as u32);
        for (index, (id, camera)) in self.cameras.iter().enumerate() {
            let mut entry = camera_list.reborrow().get(index as u32);
            entry.set_width(camera.width);
            entry.set_height(camera.height);
            entry.set_fov_y(model.cam_fovy()[*id]);
            entry.set_depth(camera.depth);
        }
        self.send(&message)?;

        let reply = self.receive(0)?;
        match reply.get_root::<message::Reader>()?.which()? {
            message::SceneReady(()) => Ok(()),
            _ => bail!("The renderer did not load the scene"),
        }
    }

    /// Returns an image per camera, in the order given to `connect`.
    pub fn render(&mut self, data: &MjData<&MjModel>) -> Result<Vec<CameraImage>> {
        self.frame += 1;
        let mut message = Builder::new_default();
        let mut request = message.init_root::<message::Builder>().init_render();
        request.set_frame(self.frame);
        request.set_time(data.time());
        let mut poses = request.reborrow().init_geoms(self.geoms.len() as u32);
        for (index, &geom) in self.geoms.iter().enumerate() {
            set_pose(
                poses.reborrow().get(index as u32),
                &data.geom_xpos()[geom],
                &data.geom_xmat()[geom],
            );
        }
        let mut poses = request.init_cameras(self.cameras.len() as u32);
        for (index, (id, _)) in self.cameras.iter().enumerate() {
            set_pose(
                poses.reborrow().get(index as u32),
                &data.cam_xpos()[*id],
                &data.cam_xmat()[*id],
            );
        }
        self.send(&message)?;

        let size = |(_, camera): &(usize, Camera)| camera.color_size() + camera.depth_size();
        let reply = self.receive(self.cameras.iter().map(size).sum())?;
        let message::Images(images) = reply.get_root::<message::Reader>()?.which()? else {
            bail!("The renderer did not send images");
        };
        let images = images?;
        ensure!(
            images.get_frame() == self.frame && images.get_time() == data.time(),
            "The images belong to a different frame"
        );
        let (pixels, depths) = (images.get_pixels()?, images.get_depths()?);
        ensure!(
            [pixels.len(), depths.len()] == [self.cameras.len() as u32; 2],
            "Expected an image per camera"
        );
        self.cameras
            .iter()
            .zip(pixels)
            .zip(depths)
            .map(|(((_, camera), bgra), depth)| {
                let (bgra, depth) = (bgra?, depth?);
                ensure!(
                    bgra.len() == camera.color_size() && depth.len() == camera.depth_size(),
                    "An image has the wrong size"
                );
                let rgb = bgra
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|p| [p[2], p[1], p[0]])
                    .collect();
                let color = RgbImage::from_raw(camera.width, camera.height, rgb)
                    .context("An image has the wrong size")?;
                let depth = camera.depth.then(|| {
                    let values = depth.as_chunks().0.iter();
                    let values = values.map(|bytes| u16::from_le_bytes(*bytes)).collect();
                    DepthImage::from_raw(camera.width, camera.height, values)
                });
                Ok(CameraImage {
                    color,
                    depth: depth.flatten(),
                })
            })
            .collect()
    }

    fn send(&mut self, message: &Builder<HeapAllocator>) -> Result<()> {
        let size = serialize::compute_serialized_size_in_words(message) * 8;
        self.stream.write_all(&u32::try_from(size)?.to_le_bytes())?;
        serialize::write_message(&mut self.stream, message)?;
        Ok(())
    }

    fn receive(&mut self, pixels_size: usize) -> Result<Reader<OwnedSegments>> {
        let mut size = [0; 4];
        self.stream
            .read_exact(&mut size)
            .context("The renderer closed the connection")?;
        let size = u32::from_le_bytes(size) as usize;
        ensure!(
            size <= pixels_size + REPLY_OVERHEAD,
            "A reply of {size} bytes is too large"
        );
        let mut options = ReaderOptions::new();
        options.traversal_limit_in_words(Some(size));
        Ok(serialize::read_message(
            (&mut self.stream).take(size as u64),
            options,
        )?)
    }
}

fn color(model: &MjModel, geom: usize) -> [f32; 4] {
    match usize::try_from(model.geom_matid()[geom]) {
        Ok(material) => model.mat_rgba()[material],
        Err(_) => model.geom_rgba()[geom],
    }
}

fn set_pose(mut pose: pose::Builder, position: &[f64; 3], rotation: &[f64; 9]) {
    let rotation = Rotation3::from_matrix_unchecked(Matrix3::from_row_slice(rotation));
    let q = UnitQuaternion::from_rotation_matrix(&rotation);
    pose.set_x(position[0] as f32);
    pose.set_y(position[1] as f32);
    pose.set_z(position[2] as f32);
    pose.set_qw(q.w as f32);
    pose.set_qx(q.i as f32);
    pose.set_qy(q.j as f32);
    pose.set_qz(q.k as f32);
}
