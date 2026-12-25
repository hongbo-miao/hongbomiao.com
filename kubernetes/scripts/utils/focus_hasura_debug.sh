#!/usr/bin/env bash
set -e

echo "# Focus Hasura Debug"
source kubernetes/scripts/utils/install_postgres.sh
source kubernetes/scripts/utils/install_dgraph.sh
source kubernetes/scripts/utils/install_graphql_server_without_opal.sh
echo "=================================================="
