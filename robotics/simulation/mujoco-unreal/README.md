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

The images go to `client/output`. `just test` checks the physics and the controller without Unreal Engine.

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
