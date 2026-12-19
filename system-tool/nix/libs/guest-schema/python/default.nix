# Python binding: pycapnp loads the schema at runtime, from the path baked in below.
{
  lib,
  buildPythonPackage,
  uv-build,
  pycapnp,
  guest-schema,
}:

buildPythonPackage {
  pname = "guest-schema";
  version = "1.0.0";
  pyproject = true;

  # Only these files are the source, so editing default.nix alone does not rebuild the package.
  src = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./pyproject.toml
      ./src
    ];
  };

  # Interpolating a derivation gives its store path, and makes it a dependency.
  postPatch = ''
    substituteInPlace src/guest_schema/__init__.py \
      --replace-fail "@guest_capnp@" "${guest-schema}/guest.capnp"
  '';

  build-system = [ uv-build ];
  dependencies = [ pycapnp ];

  pythonImportsCheck = [ "guest_schema" ];
}
