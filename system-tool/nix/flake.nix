# https://nix.dev/concepts/flakes
# A flake is a folder with flake.nix: its inputs (other flakes, pinned in flake.lock) and its outputs (packages, checks, dev shells, ...).
{
  description = "A Python app and a Rust app share a Cap'n Proto schema";

  # Every dependency, down to the C compiler, comes from this one nixpkgs commit. `nix flake update` moves it.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      # Nix builds per platform, so every output is an attribute set keyed by system.
      systems = [
        "aarch64-darwin"
        "x86_64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      # nix build .#guest-greeter → ./result -> /nix/store/<hash>-guest-greeter-1.0.0
      packages = forAllSystems (
        pkgs:
        let
          # callPackage reads a file's function arguments and fills them from pkgs, plus the extra set given here.
          guest-schema = pkgs.callPackage ./libs/guest-schema { };
          guest-schema-python = pkgs.python3Packages.callPackage ./libs/guest-schema/python {
            inherit guest-schema;
          };
          guest-list = pkgs.python3Packages.callPackage ./apps/guest-list { inherit guest-schema-python; };
          guest-greeter = pkgs.callPackage ./apps/guest-greeter { inherit guest-schema; };
        in
        {
          inherit
            guest-schema
            guest-schema-python
            guest-list
            guest-greeter
            ;
          # nix build → both programs under ./result/bin
          default = pkgs.symlinkJoin {
            name = "guest-apps";
            paths = [
              guest-list
              guest-greeter
            ];
          };
        }
      );

      # nix flake check builds every package (running its own tests) and the cross-language test.
      checks = forAllSystems (
        pkgs:
        let
          packages = self.packages.${pkgs.stdenv.hostPlatform.system};
        in
        packages
        // {
          guest-roundtrip = pkgs.callPackage ./tests/guest-roundtrip {
            inherit (packages) guest-list guest-greeter;
          };
        }
      );

      # nix develop → a shell with every build input of both apps (cargo, rustc, capnp, python with pycapnp, ...).
      devShells = forAllSystems (
        pkgs:
        let
          packages = self.packages.${pkgs.stdenv.hostPlatform.system};
        in
        {
          default = pkgs.mkShell {
            inputsFrom = [
              packages.guest-greeter
              packages.guest-list
            ];
            packages = [
              pkgs.clippy
              pkgs.rustfmt
            ];
          };
        }
      );

      # nix fmt
      formatter = forAllSystems (pkgs: pkgs.nixfmt-tree);
    };
}
