from pathlib import Path

import capnp

# libs/guest-schema/guest.capnp. The same relative path works under uv (editable install) and Bazel (runfiles).
guest_capnp = capnp.load(str(Path(__file__).resolve().parents[3] / "guest.capnp"))
