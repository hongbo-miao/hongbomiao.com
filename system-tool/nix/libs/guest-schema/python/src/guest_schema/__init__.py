import capnp

# Nix replaces the placeholder with the schema's store path at build time (see ../../default.nix).
guest_capnp = capnp.load("@guest_capnp@")
