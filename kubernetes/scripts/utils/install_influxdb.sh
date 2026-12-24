#!/usr/bin/env bash
set -e

echo "# Install InfluxDB"
# https://github.com/influxdata/helm-charts/tree/master/charts/influxdb2
helm upgrade \
  influxdb \
  influxdb2 \
  --install \
  --repo=https://helm.influxdata.com \
  --namespace=hm-influxdb \
  --create-namespace \
  --values=kubernetes/manifests/influxdb/helm/my-values.yaml
# helm uninstall influxdb --namespace=hm-influxdb
# kubectl delete namespace hm-influxdb

# http://localhost:20622
# admin
# passw0rd
echo "=================================================="
