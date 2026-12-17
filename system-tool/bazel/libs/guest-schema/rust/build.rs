// Generates Rust code from guest.capnp. Cargo and Bazel (cargo_build_script) both run this.
// Bazel passes the capnp compiler it built; with Cargo, capnp must be on PATH.
use std::env;
use std::path::PathBuf;

fn main() {
    let capnp = env::var("CAPNP").unwrap_or_else(|_| "capnp".into());
    let schema = env::var("GUEST_CAPNP").map_or_else(
        |_| PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../guest.capnp"),
        PathBuf::from,
    );
    capnpc::CompilerCommand::new()
        .capnp_executable(capnp)
        .src_prefix(schema.parent().unwrap())
        .file(&schema)
        .run()
        .unwrap();
}
