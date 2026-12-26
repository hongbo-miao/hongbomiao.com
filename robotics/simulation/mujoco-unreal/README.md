# MuJoCo physics with Unreal Engine rendering

A Franka arm moves a cube into a tray. MuJoCo computes the physics, and Unreal Engine draws the camera images that robot software would see.

```mermaid
flowchart LR
  subgraph client [Rust client]
    controller[Arm controller] -- joint targets --> physics[MuJoCo, 500 Hz]
    physics -- state --> controller
  end
  physics -- poses and time --> renderer[Unreal Engine]
  renderer -- camera images, 30 Hz --> client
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

Each run is recorded to `client/output/pick.mcap`, about 4 MB for 8 seconds. [MCAP](https://mcap.dev) is a common format for robot logs, and [Foxglove](https://foxglove.dev) and [Rerun](https://rerun.io) can open it. The times are simulation times, so a recording starts at zero.

| Topic | Rate | Content |
| --- | --- | --- |
| `/camera/overview/video`, `/camera/wrist/video` | 30 Hz | AV1 video, with a full image every second |
| `/joint_states` | 500 Hz | Position, velocity and effort of the arm joints and fingers |
| `/joint_targets` | 500 Hz | Positions that the controller asks for |
| `/cube/pose` | 30 Hz | True pose of the cube |

A new run replaces the file. Streaming does not record. On x86-64 machines, building the AV1 encoder needs `nasm`.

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
| Images | Renderer | The frame number and time from the request, and the pixels per camera |

Both sides read the messages in place, without a decoding step. TCP still copies the images between the two programs.

## Limits

- The controller gets the cube's position from the simulation, not from the images.
- The renderer draws plain colours. It has no textures, depth images or camera noise.
- The Rust bindings support MuJoCo 3.17.0, not 4.
