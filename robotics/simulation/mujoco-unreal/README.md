# MuJoCo physics with Unreal Engine rendering

A Franka arm moves a cube into a tray. MuJoCo computes the physics, and Unreal Engine draws the camera images that robot software would see.

```mermaid
flowchart LR
  subgraph client [Rust client]
    controller[Arm controller] -- joint targets --> physics[MuJoCo, 500 Hz]
    physics -- state --> controller
    physics -- joints, cube pose --> recorder[Recorder]
  end
  physics -- poses, time --> renderer[Unreal Engine, 30 Hz]
  renderer -- colour, depth --> recorder
  recorder -- AV1, PNG, joints --> file[(MCAP file)]
```

- The client owns the clock. Physics waits for the images, so each image shows exactly the state it was requested for.
- The renderer runs no physics and knows nothing about robots. It gets triangles once, then a pose per part for each frame.

## Run

This needs an Apple silicon Mac with Unreal Engine 5.9, Xcode, CMake, Rust and uv.

Start the renderer. The first run compiles Cap'n Proto, which takes about 20 seconds.

```shell
cd renderer
just dev
```

Then start the client in another terminal. The first run downloads MuJoCo and the arm, about 37 MB.

```shell
cd client
just dev
```

The recording goes to `client/output`. `just test` checks the physics and the controller without Unreal Engine.

## Replay a run

Each run is recorded to `client/output/pick.mcap`, about 6 MB for 8 seconds. [MCAP](https://mcap.dev) is a common format for robot logs, and [Foxglove](https://foxglove.dev) and [Rerun](https://rerun.io) can open it. The times are simulation times, so a recording starts at zero.

| Topic | Rate | Content |
| --- | --- | --- |
| `/camera/overview/video`, `/camera/wrist/video` | 30 Hz | AV1 video, with a full image every second |
| `/camera/wrist/depth` | 30 Hz | 16-bit PNG, in millimetres along the viewing direction, or 0 where nothing is in range |
| `/camera/overview/calibration`, `/camera/wrist/calibration` | Once | What turns a pixel and its depth into a 3D point |
| `/joint_states` | 500 Hz | Position, velocity and effort of the arm joints and fingers |
| `/joint_targets` | 500 Hz | Positions that the controller asks for |
| `/cube/pose` | 30 Hz | True pose of the cube |

A new run replaces the file. Streaming does not record. On x86-64 machines, building the AV1 encoder needs `nasm`.

## Recording formats

Colour is stored as AV1 video, and depth as 16-bit PNG.

| Data | Size | Rate | Format | Settings |
| --- | --- | --- | --- | --- |
| Overview camera | 1280×720 | 30 Hz | AV1 video | Quantizer 60, speed 10, a full image every second |
| Wrist camera | 640×480 | 30 Hz | AV1 video | The same |
| Wrist depth | 640×480 | 30 Hz | 16-bit PNG | Whole millimetres, plus the camera calibration |
| Joints | 9 joints | 500 Hz | Protobuf | Nothing left out |

### Colour: which format is smallest without visible loss?

Both cameras of one 8-second pick, 480 images. The sizes of the still image formats are scaled up from every sixth image. PSNR compares the result with the original, and higher is better.

| Format | One pick | One hour | PSNR, overview | PSNR, wrist |
| --- | --- | --- | --- | --- |
| PNG | 227 MB | 102 GB | Lossless | Lossless |
| WebP, lossless | 157 MB | 71 GB | Lossless | Lossless |
| JPEG, quality 90 | 19.2 MB | 8.6 GB | 44.6 dB | 41.5 dB |
| WebP, quality 90 | 9.5 MB | 4.3 GB | 46.0 dB | 42.2 dB |
| AVIF, quality 80 | 8.7 MB | 3.9 GB | 45.5 dB | 42.7 dB |
| **AV1 video** | **3.3 MB** | **1.5 GB** | 43.0 dB | 40.1 dB |

AV1 video is 69 times smaller than PNG, because each image is similar to the one before. It scores 1 to 3 dB lower than the other lossy formats, which is hard to see by eye. The cost is time: encoding makes the 8-second pick take 14 seconds.

### Depth: does the same answer hold?

No. MuJoCo rendered the depth of this scene from the overview position while the arm moved, with a range of 4 m and simulated sensor noise of about 4 mm at 2 m.

| Format | One image | One hour | Detail lost |
| --- | --- | --- | --- |
| Point cloud | 3686 KB | 398 GB | None |
| Point cloud, zstd | 2063 KB | 223 GB | None |
| Point cloud, Draco 14-bit | 542 KB | 59 GB | Rounded to 0.3 mm steps |
| Depth, uncompressed | 614 KB | 66 GB | Rounded to 1 mm steps |
| **Depth, 16-bit PNG** | **165 KB** | **18 GB** | Rounded to 1 mm steps |
| Depth, 10-bit AV1 | 2 to 6 KB | 0.2 to 0.7 GB | Object edges |

| Compared with the true position | Median error | Points more than 5 cm off, per image | Largest error |
| --- | --- | --- | --- |
| 16-bit PNG, mostly sensor noise | 3.7 mm | 11 | 8 cm |
| 10-bit AV1 | 1.5 mm | 187 to 343 | 0.9 to 2.2 m |

- A depth image is much smaller than a point cloud, because the pixel's position already gives the direction. The points can be calculated from it with the camera calibration.
- Rounding to whole millimetres moves a point by at most 0.6 mm, much less than the sensor noise.
- AV1 is far smaller and even smooths the noise. But it blends distances at the edges of objects, and a gripper needs those edges.
- JPEG and WebP hold only 8 bits per pixel, and AVIF holds 12, which covers 4 m in millimetres.

The recorded wrist depth has no sensor noise, so it is much smaller: 11 KB per image, or 1.1 GB per hour. Compared with MuJoCo's own depth at the same poses, 99% of the pixels differ by about 0.5 mm or less, which is the rounding.

## Watch live from another computer

The client can send the camera images to a [LiveKit](https://livekit.io) server, which passes them on to browsers as compressed video. Unreal Engine does not change, and a real robot could publish its cameras the same way.

```mermaid
flowchart LR
  subgraph cloud [Simulation machine]
    client[Rust client] <-- raw images --> renderer[Unreal Engine]
    client -- video --> livekit[LiveKit]
  end
  livekit -- video --> browser1[Browser]
  livekit -- video --> browser2[Browser]
```

This also needs Docker. With the renderer running, start each of these in its own terminal:

```shell
just dev-livekit
just dev-viewer
just client/dev-stream
```

Then print a private link. It lets one person watch, but not publish. It must be opened within 12 hours, but does not cut off someone who is already watching.

```shell
just viewer-link alice
```

The cameras run at 30 images per second. `just client/dev-stream 127.0.0.1 60` asks for 60, and reaches about 58 on an Apple M5 Pro.

By default, only the same machine can watch. To watch from elsewhere, connect both machines to a private network such as Tailscale and give the simulation machine's address there:

```shell
just host=100.64.0.1 dev-livekit
just host=100.64.0.1 dev-viewer
just client/dev-stream 100.64.0.1
just host=100.64.0.1 viewer-link alice
```

Do not open these ports to the internet. The page and the passes are sent without TLS, so they rely on the private network for encryption.

## Protocol

The client connects to TCP port 5555 on the same machine. Messages are [Cap'n Proto](https://capnproto.org), defined in [renderer.capnp](schemas/renderer.capnp), and each one follows its size in bytes as a little-endian `uint32`.

| Message | Sender | Content |
| --- | --- | --- |
| Scene | Client | Triangles, colours and camera sizes, sent once |
| Scene ready | Renderer | Nothing |
| Render | Client | Frame number, simulation time, and a pose per part and camera |
| Images | Renderer | The frame number and time from the request, and the pixels and depth per camera |

Both sides read the messages in place, without a decoding step. TCP still copies the images between the two programs.

## Limits

- The controller gets the cube's position from the simulation, not from the images.
- The renderer draws plain colours. It has no textures or camera noise, and depth is perfect, unlike from a real sensor.
- The Rust bindings support MuJoCo 3.17.0, not 4.
