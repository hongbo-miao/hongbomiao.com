@0xe16c6a3df8f17ac8;

# Every message on the connection is a little-endian uint32 size in bytes, then a Message.
# Positions are in metres in MuJoCo's right-handed, Z-up world.

struct Message {
  union {
    scene @0 :Scene;
    render @1 :Render;
    sceneReady @2 :Void;
    images @3 :Images;
  }
}

struct Scene {
  meshes @0 :List(Mesh);
  geoms @1 :List(Geom);
  cameras @2 :List(Camera);
}

struct Mesh {
  # Position and normal (6 numbers) per vertex. Every three vertices form a triangle.
  vertices @0 :List(Float32);
}

struct Geom {
  mesh @0 :UInt32;
  # sRGB, from 0 to 1
  red @1 :Float32;
  green @2 :Float32;
  blue @3 :Float32;
}

struct Camera {
  width @0 :UInt32;
  height @1 :UInt32;
  # Vertical field of view in degrees
  fovY @2 :Float64;
  # Whether to send depth as well
  depth @3 :Bool;
}

struct Pose {
  x @0 :Float32;
  y @1 :Float32;
  z @2 :Float32;
  qw @3 :Float32;
  qx @4 :Float32;
  qy @5 :Float32;
  qz @6 :Float32;
}

struct Render {
  frame @0 :UInt64;
  # Simulation time in seconds
  time @1 :Float64;
  # In the order of the scene
  geoms @2 :List(Pose);
  cameras @3 :List(Pose);
}

struct Images {
  # Copied from the request
  frame @0 :UInt64;
  time @1 :Float64;
  # BGRA per camera
  pixels @2 :List(Data);
  # Little-endian uint16 millimetres per camera, measured along its viewing direction.
  # A pixel is 0 where nothing is in range, and the data is empty for a camera without depth.
  depths @3 :List(Data);
}
