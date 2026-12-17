#!/usr/bin/env bash
set -euo pipefail

guest_list="$1"
guest_greeter="$2"

[[ "$("${guest_list}" Alice Bob | "${guest_greeter}")" == $'Welcome Alice!\nWelcome Bob!' ]]
