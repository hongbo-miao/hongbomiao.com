#!/usr/bin/env bash
set -e

echo "# Install Kubeflow Pipelines"
# https://www.kubeflow.org/docs/components/pipelines/v2/installation/quickstart/
# https://github.com/kubeflow/pipelines/releases?q=Version
export PIPELINE_VERSION=2.0.0
kubectl apply --kustomize="github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=${PIPELINE_VERSION}"
kubectl wait crd/applications.app.k8s.io --for=condition=established --timeout=60s
kubectl apply --kustomize="github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=${PIPELINE_VERSION}"
# kubectl delete --kustomize="github.com/kubeflow/pipelines/manifests/kustomize/env/dev?ref=${PIPELINE_VERSION}"
# kubectl delete --kustomize="github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=${PIPELINE_VERSION}"
# kubectl delete namespace kubeflow
echo "=================================================="

echo "# Install Kubeflow Trainer"
# https://trainer.kubeflow.org/en/latest/operator-guides/installation.html
kubectl apply --server-side --kustomize=kubernetes/manifests/kubeflow/kubeflow-trainer/manager
kubectl wait deployment --all --for=condition=available --namespace=kubeflow-system --timeout=300s
kubectl apply --server-side --kustomize=kubernetes/manifests/kubeflow/kubeflow-trainer/runtimes
# kubectl delete --kustomize=kubernetes/manifests/kubeflow/kubeflow-trainer/runtimes
# kubectl delete --kustomize=kubernetes/manifests/kubeflow/kubeflow-trainer/manager
echo "=================================================="

echo "# Create a PyTorch training job"
kubectl create --filename=https://raw.githubusercontent.com/kubeflow/trainer/master/examples/yaml/01-multi-node.yaml
# kubectl get trainjobs
# kubectl logs --selector=jobset.sigs.k8s.io/jobset-name=multi-node-example
echo "=================================================="
