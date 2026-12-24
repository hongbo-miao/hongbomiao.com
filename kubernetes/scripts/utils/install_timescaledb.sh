#!/usr/bin/env bash
set -e

echo "# Install TimescaleDB"
# https://docs.timescale.com/install/latest/installation-kubernetes/#install-timescaledb-on-kubernetes
helm upgrade \
  timescale \
  timescaledb-single \
  --install \
  --repo=https://charts.timescale.com \
  --namespace=hm-timescale \
  --create-namespace \
  --values=kubernetes/manifests/timescaledb/helm/my-values.yaml
# helm uninstall timescale --namespace=hm-timescale
# kubectl delete namespace hm-timescale
echo "=================================================="
