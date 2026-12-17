# OpenShell

OpenShell runs AI agents in sandboxes. All outbound traffic goes through a supervisor that checks each connection (L4) and each HTTP request (L7) against a policy. The default is deny-all, and policies reload without a restart.

```mermaid
flowchart TD
    cli["openshell CLI"] -->|"localhost:8080<br/>Tilt port-forward"| gateway

    subgraph agentSandboxSystem["agent-sandbox-system"]
        controller["agent-sandbox-controller"]
    end

    subgraph openshell["openshell"]
        gateway["gateway"]
        sandbox[["Sandbox CR"]]
        supervisor["supervisor Pod<br/><i>policy proxy</i>"]
        workload["workload Pod"]
    end

    gateway -->|creates| sandbox
    gateway -->|creates| supervisor
    controller -->|"Sandbox CR → Pod"| workload
    supervisor <-->|"port 5500"| workload
    supervisor -->|"allowed by policy"| github(["api.github.com"])
```

## Setup

```bash
brew install openshell
just kind-up
just tilt-up
just gateway-add
just policy-lint
just sandbox-create
```

## Policy

[policies/github-reader.yaml](policies/github-reader.yaml) is the sandbox's whole policy, kept in git:

- `filesystem_policy` and `landlock` apply when the sandbox starts, so `sandbox-create` passes the file with `--policy`. `hard_requirement` refuses to start the sandbox if Landlock cannot enforce them.
- `network_policies` reload live. After editing them, `just policy-set` applies the file; it reports `Policy unchanged` when nothing differs.
- `just policy-lint` validates the file offline, without a gateway, so it can run in CI.

`just test-policy` checks the policy by sending requests from inside the sandbox. It changes nothing; each test fails only if OpenShell does not do what its name says:

| Test | Request | Expected |
| --- | --- | --- |
| `test-github-get-allowed` | `GET api.github.com` | Allowed by the `github_api` rule |
| `test-github-post-denied` | `POST api.github.com` | Denied at L7: the host is allowed, but the rule is read-only |
| `test-pypi-get-denied` | `GET pypi.org` | Denied at L4: no rule lists it, and anything unlisted is denied |

`just logs` shows each decision:

```text
NET:OPEN [INFO] ALLOWED /usr/bin/curl -> api.github.com:443 [policy:github_api engine:opa]
HTTP:POST [MED] DENIED POST https://api.github.com/user/repos [policy:github_api engine:l7]
NET:OPEN [MED] DENIED /usr/bin/curl -> pypi.org:443 [reason:transparent_tcp_policy_denied]
```

Sandboxes and policies live in the gateway's database, not in Kubernetes, and have no Argo CD or OpenTofu integration. Only the gateway (the Helm chart) and Agent Sandbox are managed as code; the policy file is applied by the CLI, for example from a CI job.

`just kubernetes-sandbox-resources` lists what the gateway created for the sandbox: the Sandbox CR, workload and supervisor Pods, NetworkPolicies, and a workspace PVC.
