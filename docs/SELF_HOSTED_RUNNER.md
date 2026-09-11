# Ephemeral WSL full-evidence runner

The private manual `full-evidence.yml` gate is the only workflow allowed to use the
local RTX 4090 WSL evidence runtime. It never runs for a pull request or push and never
writes to sealed scientific inputs.

From Windows PowerShell, run:

```powershell
./scripts/ci/start_ephemeral_runner.ps1 -Ref main
```

The script verifies the canonical repository is private, resolves the latest official
Actions runner and its published SHA-256 checksum, obtains a short-lived registration
token without printing it, registers as normal user `bjw-0` with `--ephemeral`, waits
for the runner, dispatches the gate, waits for success, and fails closed unless GitHub
auto-deregisters it. It does not install a service. The runner directory is
`/home/bjw-0/actions-runner-deviceguard`; retain it only for diagnostic inspection and
remove it before a later one-job registration.

Never use this runner with a public repository.
