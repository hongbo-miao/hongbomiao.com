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

This needs an Apple silicon Mac with Unreal Engine 5.9, Xcode, Rust and uv.

Start the renderer:

```shell
cd renderer
just dev
```

Then start the client in another terminal. The first run downloads MuJoCo and the arm, about 37 MB.

```shell
cd client
just dev
```

The images go to `client/output`. `just test` checks the physics and the controller without Unreal Engine.

## Protocol

The client connects to TCP port 5555 on the same machine. Each message is a `uint32` type, a `uint32` payload size and the payload. Numbers are little-endian.

| Type | Message | Sender | Payload |
| --- | --- | --- | --- |
| 1 | Scene | Client | `uint32` JSON size, JSON with `meshes`, `geoms` and `cameras`, then 6 `float32` per vertex: position and normal |
| 2 | Render | Client | `uint64` frame number, `float64` simulation time, then 7 `float32` per geom and per camera: position and quaternion (w, x, y, z) |
| 3 | Scene ready | Renderer | Empty |
| 4 | Images | Renderer | The frame number and time from the request, then BGRA pixels per camera |

Positions are in metres in MuJoCo's right-handed, Z-up world. The renderer converts them.

## Limits

- The controller gets the cube's position from the simulation, not from the images.
- The renderer draws plain colours. It has no textures, depth images or camera noise.
- The Rust bindings support MuJoCo 3.17.0, not 4.
