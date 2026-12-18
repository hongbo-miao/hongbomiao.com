// Generates Rust code from guest.capnp. Cargo runs this before compiling the crate.
// The capnp compiler comes from PATH. Nix passes the schema's store path; in `nix develop`, the default works.
use std::env;
use std::path::PathBuf;

fn main() {
    let schema = env::var("GUEST_CAPNP").map_or_else(
        |_| PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../guest.capnp"),
        PathBuf::from,
    );
    capnpc::CompilerCommand::new()
        .src_prefix(schema.parent().unwrap())
        .file(&schema)
        .run()
        .unwrap();
}
