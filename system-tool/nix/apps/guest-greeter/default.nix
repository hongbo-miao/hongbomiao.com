# Rust app. Cargo cannot download in the sandbox, so Nix fetches every crate in Cargo.lock first, checked against its hash.
{
  lib,
  rustPlatform,
  capnproto,
  guest-schema,
}:

rustPlatform.buildRustPackage {
  pname = "guest-greeter";
  version = "1.0.0";

  # The Cargo workspace lives at the root, so the source is the root, filtered to the files Cargo needs.
  src = lib.fileset.toSource {
    root = ../..;
    fileset = lib.fileset.unions [
      ../../Cargo.toml
      ../../Cargo.lock
      ./Cargo.toml
      ./src
      ../../libs/guest-schema/rust
    ];
  };
  cargoLock.lockFile = ../../Cargo.lock;

  # Builds this crate only, and runs the #[cfg(test)] tests in main.rs during the build.
  buildAndTestSubdir = "apps/guest-greeter";

  # build.rs generates Rust code from the schema with the capnp compiler, found on PATH.
  nativeBuildInputs = [ capnproto ];
  env.GUEST_CAPNP = "${guest-schema}/guest.capnp";

  meta.mainProgram = "guest-greeter";
}
