#!/usr/bin/env bash
set -e

cd "$(git rev-parse --show-toplevel)"

# Optional: focus_opa_debug.sh, install_linkerd_buoyant.sh, install_yugabyte.sh
is_debug=false

export ORG_DOMAIN="k8s-hongbomiao.com"

CLUSTERS=("west")

source kubernetes/scripts/utils/set_up_k3d.sh "${CLUSTERS[@]}"

if [ $is_debug = false ]; then
  source kubernetes/scripts/utils/install_linkerd.sh "${CLUSTERS[@]}"
fi

for cluster in "${CLUSTERS[@]}"; do
  echo "# Install Ingress on: k3d-${cluster}"
  helm upgrade \
    traefik \
    traefik \
    --install \
    --repo=https://traefik.github.io/charts \
    --kube-context="k3d-${cluster}" \
    --namespace=hm-traefik \
    --create-namespace
  echo "=================================================="
done
if [ $is_debug = false ]; then
  source kubernetes/scripts/utils/patch_ingress.sh "${CLUSTERS[@]}"
fi
sleep 30

echo "# West cluster"
kubectl config use-context k3d-west
echo "=================================================="

if [ $is_debug = false ]; then
  source kubernetes/scripts/utils/install_linkerd_viz.sh
  source kubernetes/scripts/utils/install_linkerd_jaeger.sh
  source kubernetes/scripts/utils/install_fluent_bit.sh
fi

source kubernetes/scripts/utils/install_elastic.sh
source kubernetes/scripts/utils/install_dgraph.sh
source kubernetes/scripts/utils/install_postgres.sh
if [ $is_debug = false ]; then
  source kubernetes/scripts/utils/install_hm_kafka.sh
  source kubernetes/scripts/utils/install_hm_kafka_opa_kafka_connect.sh
fi
source kubernetes/scripts/utils/install_west_cluster_apps.sh
source kubernetes/scripts/utils/secure_opal_server.sh
source kubernetes/scripts/utils/secure_config_loader.sh
