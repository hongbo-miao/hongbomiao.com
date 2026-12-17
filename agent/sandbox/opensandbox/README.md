# OpenSandbox

OpenSandbox on kind, with [Agent Sandbox](https://github.com/kubernetes-sigs/agent-sandbox) running the sandboxes. An egress sidecar in each sandbox enforces [policies/github-reader.json](policies/github-reader.json): allow `api.github.com`, deny everything else.

## Setup

Create the cluster:

```bash
just kind-up
```

Install Agent Sandbox and OpenSandbox, and port-forward the server (`8080`) and ingress gateway (`28888`). Keep it running, and run the rest in another terminal once all resources are green:

```bash
just tilt-up
```

Create the sandbox with the policy:

```bash
just sandbox-create
```

Check what was created (Sandbox CR, Pod, Service):

```bash
just kubernetes-sandbox-resources
```

Check the policy in effect:

```bash
just egress-get
```

## Tests

Each test runs `curl` inside the sandbox and fails if the policy does not do what its name says.

`GET api.github.com` is allowed. It prints a GitHub zen quote:

```bash
just test-github-get-allowed
```

`GET pypi.org` is denied at DNS. It prints `curl: (6) Could not resolve host: pypi.org`:

```bash
just test-pypi-get-denied
```

`GET 1.1.1.1` skips DNS and is dropped by nftables. It prints `curl: (28) Connection timed out`:

```bash
just test-ip-get-denied
```

Run all three:

```bash
just test-policy
```

Show the egress sidecar's decisions:

```bash
just logs
```

## Clean up

```bash
just sandbox-delete
```

```bash
just kind-down
```
