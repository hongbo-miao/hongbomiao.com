#!/usr/bin/env bash
set -e

echo "# Setup kind"
kind create cluster --name=west --config=kind/west-cluster-config.yaml
# Delete: kind delete cluster --name=west

kubectl config use-context kind-west
echo "=================================================="

echo "# Install Ingress"
helm upgrade \
  traefik \
  traefik \
  --install \
  --repo=https://traefik.github.io/charts \
  --namespace=hm-traefik \
  --create-namespace
echo "=================================================="
