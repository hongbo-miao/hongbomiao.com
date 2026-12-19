# The schema as a derivation of its own, so the Python and Rust bindings depend on its store path.
# Editing guest.capnp changes that path, which rebuilds both bindings and everything above them, and nothing else.
{ runCommand, capnproto }:

runCommand "guest-schema"
  {
    # Tools for the build script. The sandbox has nothing else: no network, no /usr/bin, no $HOME.
    nativeBuildInputs = [ capnproto ];
  }
  ''
    # `capnp compile -o-` only parses and type-checks, so an invalid schema fails here first.
    capnp compile -o- ${./guest.capnp} > /dev/null
    mkdir -p "$out"
    cp ${./guest.capnp} "$out/guest.capnp"
  ''
