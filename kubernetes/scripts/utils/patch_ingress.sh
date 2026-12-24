#!/usr/bin/env bash
set -e

CLUSTERS=("$@")

for cluster in "${CLUSTERS[@]}"; do
  echo "# Patch Ingress on: k3d-${cluster}"
  kubectl patch deployment traefik \
    --context="k3d-${cluster}" \
    --namespace=hm-traefik \
    --patch "$(cat kubernetes/patches/traefik-deployment-patch.yaml)"
  echo "=================================================="
done
