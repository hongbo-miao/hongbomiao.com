# Python app. Its pytest tests run as part of the build, so a failing test fails `nix build`.
{
  lib,
  buildPythonApplication,
  uv-build,
  pytestCheckHook,
  guest-schema-python,
}:

buildPythonApplication {
  pname = "guest-list";
  version = "1.0.0";
  pyproject = true;

  src = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./pyproject.toml
      ./src
      ./tests
    ];
  };

  build-system = [ uv-build ];
  dependencies = [ guest-schema-python ];
  nativeCheckInputs = [ pytestCheckHook ];

  # What `nix run .#guest-list` runs.
  meta.mainProgram = "guest-list";
}
