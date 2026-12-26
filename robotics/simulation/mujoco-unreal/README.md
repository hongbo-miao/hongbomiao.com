# Robot simulation with MuJoCo and Unreal Engine

A Franka arm picks up a cube and puts it in a tray. MuJoCo computes the physics, and Unreal Engine draws what the robot's cameras would see. Each run is recorded to a file or streamed live to a browser.

## How it works

```mermaid
flowchart LR
  subgraph client [Rust client]
    controller[Arm controller] -- joint targets --> physics[MuJoCo, 500 Hz]
    physics -- state --> controller
    physics -- joints, cube pose --> recorder[Recorder]
    stream[Live stream]
  end
  physics -- poses, time --> renderer[Unreal Engine, 30 Hz]
  renderer -- colour, depth --> recorder
  renderer -. colour .-> stream
  recorder -- AV1, PNG, joints --> file[(MCAP file)]
  stream -. video .-> livekit[LiveKit]
  livekit -. video .-> browser[Remote browser]
```

- **Rust client:** runs the controller and MuJoCo, and then records (solid lines) or streams (dotted lines).
- **Unreal Engine:** only draws. It gets the shapes once, then the poses for each frame.
- **In step:** physics waits for the images, so each image shows exactly the state it was requested for.

The two programs talk over TCP on the same machine, with [Cap'n Proto](https://capnproto.org) messages defined in [renderer.capnp](schemas/renderer.capnp).

## Run

You need an Apple silicon Mac with Unreal Engine 5.9, Xcode, CMake, Rust, uv and just. Run all commands from this folder.

Start the renderer:

```shell
just renderer/dev
```

Run the pick in another terminal. The first time, this downloads MuJoCo and the arm:

```shell
just client/dev
```

Then open `client/output/pick.mcap` in [Foxglove](https://foxglove.dev) or [Rerun](https://rerun.io). The next run replaces it.

`just client/test` checks the physics, the controller and the recorder without Unreal Engine.

## Recording

An 8-second pick takes about 6 MB.

| Topic | Rate | Content |
| --- | --- | --- |
| `/camera/overview/video` | 30 Hz | AV1 video, 1280×720 |
| `/camera/wrist/video` | 30 Hz | AV1 video, 640×480 |
| `/camera/wrist/depth` | 30 Hz | 16-bit PNG in millimetres, 640×480 |
| `/camera/{overview,wrist}/calibration` | Once | Turns a pixel and its depth into a 3D point |
| `/joint_states`, `/joint_targets` | 500 Hz | Measured and requested joint positions |
| `/cube/pose` | 30 Hz | True pose of the cube |

### Why AV1 for colour

It is 69 times smaller than PNG, and the loss is hard to see. PSNR measures how close an image is to the original, and higher is better.

| Both cameras | One hour | PSNR, overview and wrist |
| --- | --- | --- |
| PNG | 102 GB | Lossless |
| JPEG, quality 90 | 8.6 GB | 44.6 and 41.5 dB |
| **AV1** | **1.5 GB** | 43.0 and 40.1 dB |

### Why PNG for depth

AV1 is smaller, but it blends distances at the edges of objects, which a gripper needs. These numbers are from one camera with simulated sensor noise.

| One camera | One hour | Points more than 5 cm off, per image |
| --- | --- | --- |
| Point cloud | 398 GB | Only from sensor noise |
| **16-bit PNG** | **18 GB** | 11, from sensor noise |
| 10-bit AV1 | Under 1 GB | 187 to 343 |

## Watch live

The colour cameras can be streamed to browsers through [LiveKit](https://livekit.io), which needs Docker.

With the renderer running, start each of these in its own terminal:

```shell
just dev-livekit
just dev-viewer
just client/dev-stream
```

Then print a private link for one person, valid for 12 hours:

```shell
just viewer-link alice
```

To watch from another computer, connect both to a private network such as Tailscale, and use the simulation machine's address there:

```shell
just host=100.64.0.1 dev-livekit
just host=100.64.0.1 dev-viewer
just client/dev-stream 100.64.0.1
just host=100.64.0.1 viewer-link alice
```

Do not open these ports to the internet, because the page and the links are sent without encryption.

## Limits

- The controller gets the cube's position from the simulation, not from the images.
- The images have no textures or noise, and the recorded depth is perfect.
- The Rust bindings support MuJoCo 3.17.0, not 4.
