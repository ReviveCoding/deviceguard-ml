# Branch Protection and Actions Settings

Status: `PLAN_LIMITED_BRANCH_PROTECTION`

GitHub returned HTTP 403 for private-repository branch protection with the
message: "Upgrade to GitHub Pro or make this repository public to enable this
feature." The canonical repository remains private; it was not made public to
work around the account-plan limitation.

The intended required checks remain:

- `DeviceGuard / Ubuntu Core`
- `DeviceGuard / Windows Portability`
- `DeviceGuard / macOS CoreML Runtime`

Repository Actions settings were hardened successfully:

- default workflow token permission: read
- pull-request approval by workflow token: disabled
- allowed actions: GitHub-authored actions plus local actions only
- immutable action SHA pinning: required

Force-push and branch-deletion protection could not be configured because the
same private-repository plan limitation prevents the branch-protection ruleset.
