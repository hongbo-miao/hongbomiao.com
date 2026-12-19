# Pipes the Python app into the Rust app. A check is a derivation too: it passes if the build succeeds.
{
  lib,
  runCommand,
  guest-list,
  guest-greeter,
}:

runCommand "guest-roundtrip" { } ''
  set -o pipefail
  output=$(${lib.getExe guest-list} Alice Bob | ${lib.getExe guest-greeter})
  [[ "$output" == $'Welcome Alice!\nWelcome Bob!' ]]
  # A derivation must create $out, even an empty one.
  touch "$out"
''
