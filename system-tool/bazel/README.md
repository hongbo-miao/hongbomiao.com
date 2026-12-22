# Bazel

A Python app and a Rust app share a [Cap'n Proto](https://capnproto.org) schema. [Bazel](https://github.com/bazelbuild/bazel) builds both, generates the Rust code, and tests them together.

```text
.
├── MODULE.bazel             # rule sets, toolchains, external dependencies
├── pyproject.toml, uv.lock  # uv workspace (Python)
├── Cargo.toml, Cargo.lock   # Cargo workspace (Rust)
├── apps/
│   ├── guest-list/          # Python: writes guests to stdout
│   └── guest-greeter/         # Rust: reads guests from stdin, prints welcomes
├── libs/
│   └── guest-schema/        # guest.capnp + Python and Rust bindings
└── tests/
    └── guest-roundtrip/     # pipes guest-list into guest-greeter
```

## Run

```shell
brew install bazelisk
bazel test //...   # first run builds toolchains and the capnp compiler (a few minutes)

bazel build //apps/...
bazel-bin/apps/guest-list/guest-list Alice Bob | bazel-bin/apps/guest-greeter/guest-greeter

bazel query "rdeps(//..., //libs/guest-schema:guest.capnp)"   # what a schema change affects
```

## Concepts

- **Labels**: `//apps/guest-greeter:guest-greeter_test` is a target in a package (a folder with `BUILD.bazel`). `//...` means all targets, and `@crates//:capnp` is an external one.
- **Caching**: Bazel rebuilds and retests only what a change affects, across languages.
- **Dependencies**: Python packages come from `uv.lock` (`@pypi_deps//...`), Rust crates from `Cargo.lock` (`@crates//...`). Python's version comes from `.python-version` and `pyproject.toml`. Rust's is set in `MODULE.bazel`.
- **Code generation**: Python loads `guest.capnp` at runtime. Rust generates code at build time in `build.rs`, which Bazel runs with a `capnp` compiler it builds from source.
- **Visibility**: libraries are visible to `//apps`, and apps only to `//tests`.
- **Runfiles**: the roundtrip test lists both apps as `data`, so Bazel builds them and places them where the test can run them. Then it pipes one into the other, exactly like the Run section.
