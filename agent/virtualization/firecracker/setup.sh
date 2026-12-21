#!/usr/bin/env bash
# Downloads Firecracker, a guest kernel, and an Ubuntu rootfs into ~/firecracker-lab, and adds an SSH key to the rootfs.
# Runs inside the Lima VM.
set -euo pipefail

version="v1.19.0"
ci_artifacts_url="https://s3.amazonaws.com/spec.ccfc.min/firecracker-ci/20261216-389b9d58e0cc-0/aarch64"
lab="${HOME}/firecracker-lab"
mkdir -p "${lab}"
cd "${lab}"

curl --fail --location --proto '=https' --silent --show-error "https://github.com/firecracker-microvm/firecracker/releases/download/${version}/firecracker-${version}-aarch64.tgz" | tar --extract --gzip
mv "release-${version}-aarch64/firecracker-${version}-aarch64" firecracker
rm -r "release-${version}-aarch64"

# Uncompressed kernel: Firecracker loads it into guest memory and jumps to it, with no bootloader or firmware
curl --fail --location --proto '=https' --silent --show-error --output vmlinux "${ci_artifacts_url}/vmlinux-6.1.188"

curl --fail --location --proto '=https' --silent --show-error --output ubuntu-24.04.squashfs "${ci_artifacts_url}/ubuntu-24.04.squashfs"
sudo unsquashfs -quiet ubuntu-24.04.squashfs
ssh-keygen -q -t ed25519 -N "" -f id_ed25519
sudo cp id_ed25519.pub squashfs-root/root/.ssh/authorized_keys
truncate --size=1G ubuntu-24.04.ext4
sudo mkfs.ext4 -q -F -d squashfs-root ubuntu-24.04.ext4
sudo rm -r squashfs-root ubuntu-24.04.squashfs

ls -lh "${lab}"
