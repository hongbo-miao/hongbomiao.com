#!/usr/bin/env bash
set -e

echo "# Install Spark"
# https://hub.docker.com/r/apache/spark
kubectl apply --filename=kubernetes/manifests/spark/hm-spark-namespace.yaml
kubectl apply --filename=kubernetes/manifests/spark
# kubectl delete --filename=kubernetes/manifests/spark
echo "=================================================="
