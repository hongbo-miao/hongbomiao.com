# Firecracker

Firecracker is a virtual machine monitor (VMM) that runs microVMs on Linux KVM. Agent sandboxes such as E2B and OpenSandbox's Fast Sandbox use it for isolation, and use its snapshots to pause a sandbox and resume it later.

This lab boots a microVM by calling the Firecracker API with `curl`, then saves it to a snapshot, stops it, and restores it into a new Firecracker process with its memory intact.

macOS has no KVM, so Firecracker runs one level down, in a Lima VM with nested virtualization:

```text
macOS (your Mac)
└─ Apple Virtualization.framework (vz), the Mac's hypervisor
  └─ hongbo-miao@lima-hm-firecracker:/lab$  ← Lima VM: Ubuntu, kernel 6.8, provides /dev/kvm
    └─ firecracker process (a normal Linux process that uses /dev/kvm)
      └─ root@ubuntu-fc-uvm:~#              ← microVM: Ubuntu, kernel 6.1, 1 GiB RAM, 2 vCPUs
```

## Setup

On macOS, install Lima and create the VM. It mounts this directory read-only at `/lab`:

```bash
# macOS
brew install lima
just vm-create
```

The lab uses two terminals, each with a shell in the VM. Everything below runs inside the VM, not on macOS:

- **Terminal 1** runs Firecracker. Its output is the microVM's serial console.
- **Terminal 2** runs every other command. Its prompt stays `...@lima-hm-firecracker:/lab$`.

In both terminals, open a shell in the VM. The prompt changes to `...@lima-hm-firecracker:/lab$`:

```bash
# Terminal 1 and terminal 2, on macOS
just vm-shell
```

In terminal 2, download Firecracker, a guest kernel, and an Ubuntu rootfs into `~/firecracker-lab`:

```bash
# Terminal 2, in the VM
just setup
```

Create the TAP device that connects the guest's `eth0` to the VM:

```bash
# Terminal 2, in the VM
just network-up
```

## Boot a microVM

In terminal 1, start Firecracker. It serves the API on `~/firecracker-lab/firecracker.socket` and prints the guest's serial console. Keep it running:

```bash
# Terminal 1, in the VM
just firecracker
```

In terminal 2, configure the microVM and start it. Each `curl` sets one part of it: machine size, kernel, disk, network, then `InstanceStart`:

```bash
# Terminal 2, in the VM
just boot
```

The guest's boot log appears in terminal 1, ending with a `root@ubuntu-fc-uvm:~#` prompt. Terminal 1 is now the microVM's own console, so a command typed there runs inside the microVM, which has no `just`. Leave it alone. In terminal 2, check the state, which prints `Running`:

```bash
# Terminal 2, in the VM
just state
```

In terminal 2, start a counter that only exists in guest RAM, then read it:

```bash
# Terminal 2, in the VM
just counter-start
just counter
```

```text
counter: 6, uptime: 42.23 s
```

## Snapshot and restore

In terminal 2, pause the microVM and save it to `~/firecracker-lab/snapshot`:

```bash
# Terminal 2, in the VM
just snapshot-create
```

```text
1.1G -rw-rw-r-- 1 ... 1.0G memory
286M -rw-rw-r-- 1 ... 1.0G rootfs.ext4
12K  -rw-rw-r-- 1 ... 11K vmstate
```

- `memory` is the guest's 1 GiB of RAM.
- `vmstate` is everything else the guest was running on: vCPU registers, interrupt controller, timers, and virtio device queues.
- `rootfs.ext4` is a copy of the disk. Firecracker does not snapshot disks, so the disk is saved with the memory, which caches its contents.

Stop Firecracker. `Ctrl+C` in terminal 1 does not work, because Firecracker forwards it to the guest's console:

```bash
# Terminal 2, in the VM
just firecracker-stop
```

The microVM is gone, and only the files remain. Start an empty Firecracker again:

```bash
# Terminal 1, in the VM
just firecracker
```

In terminal 2, load the snapshot into it:

```bash
# Terminal 2, in the VM
just snapshot-load
```

```text
Loaded and resumed in 0.002751 s
```

In terminal 2, read the counter again:

```bash
# Terminal 2, in the VM
just counter
```

```text
counter: 7, uptime: 43.80 s
```

The counter continues from 6 instead of starting over, so the process and its memory came back. The guest's uptime also continues from where it stopped: the time it spent as files is hidden from it.

## Why restore takes milliseconds

Firecracker does not read the 1 GiB memory file on load. It maps it with `mmap(MAP_PRIVATE)`:

- A page is read from the file the first time the guest touches it.
- A page the guest writes becomes a private copy, so the file never changes and many microVMs can share one snapshot.

Compare the Firecracker process's memory (RSS, in KiB) before the snapshot, right after the load, and a few seconds later. Run this in terminal 2:

```bash
# Terminal 2, in the VM
just rss
```

```text
131592  before the snapshot
15888   right after the load
62000   3 seconds later, as the guest touches its pages again
```

## Clean up

In terminal 2, stop Firecracker with `just firecracker-stop`. Then exit both VM shells and delete the VM on macOS:

```bash
# macOS
just vm-delete
```
