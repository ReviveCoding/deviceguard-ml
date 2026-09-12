[CmdletBinding()]
param([string]$Repository = "ReviveCoding/deviceguard-ml", [string]$Ref = "main")
$ErrorActionPreference = "Stop"
$repo = gh repo view $Repository --json visibility,nameWithOwner | ConvertFrom-Json
if ($repo.nameWithOwner -ne $Repository -or $repo.visibility -ne "PRIVATE") { throw "Refusing non-private or non-canonical repository" }
if ((wsl -d Ubuntu-22.04 -- whoami).Trim() -ne "bjw-0") { throw "Runner must execute as normal bjw-0 user" }
$release = gh api repos/actions/runner/releases/latest | ConvertFrom-Json
$version = $release.tag_name.TrimStart("v")
$asset = "actions-runner-linux-x64-$version.tar.gz"
$checksumMatch = [regex]::Match($release.body, "(?m)^- " + [regex]::Escape($asset) + ".*?([0-9a-f]{64})")
if (-not $checksumMatch.Success) { throw "Official runner checksum not found" }
$checksum = $checksumMatch.Groups[1].Value
$url = "https://github.com/actions/runner/releases/download/$($release.tag_name)/$asset"
$registration = gh api --method POST "repos/$Repository/actions/runners/registration-token" | ConvertFrom-Json
if (-not $registration.token) { throw "Registration token request failed" }
$env:DG_RUNNER_TOKEN = $registration.token
$env:DG_RUNNER_URL = $url
$env:DG_RUNNER_SHA = $checksum
$env:DG_RUNNER_ASSET = $asset
$env:WSLENV = "DG_RUNNER_TOKEN/u:DG_RUNNER_URL/u:DG_RUNNER_SHA/u:DG_RUNNER_ASSET/u"
try {
    wsl -d Ubuntu-22.04 -- bash -lc 'set -euo pipefail; set +x; umask 077; test ! -e /home/bjw-0/actions-runner-deviceguard; mkdir /home/bjw-0/actions-runner-deviceguard; cd /home/bjw-0/actions-runner-deviceguard; curl --fail --location --silent --show-error "$DG_RUNNER_URL" --output "$DG_RUNNER_ASSET"; printf "%s  %s\n" "$DG_RUNNER_SHA" "$DG_RUNNER_ASSET" | sha256sum --check --status; tar xzf "$DG_RUNNER_ASSET"; ./config.sh --url https://github.com/ReviveCoding/deviceguard-ml --token "$DG_RUNNER_TOKEN" --ephemeral --unattended --name "deviceguard-wsl-ephemeral-$(date +%s)" --labels deviceguard,rtx4090,wsl,evidence --disableupdate'
    if ($LASTEXITCODE -ne 0) { throw "WSL runner download, checksum, or registration failed" }
} finally {
    Remove-Item Env:DG_RUNNER_TOKEN -ErrorAction SilentlyContinue
}
$runnerArguments = @("-d", "Ubuntu-22.04", "--", "bash", "-lc", '"cd /home/bjw-0/actions-runner-deviceguard && exec ./run.sh"')
$runner = Start-Process -FilePath "wsl.exe" -ArgumentList $runnerArguments -WindowStyle Hidden -PassThru
$online = $false
for ($attempt = 0; $attempt -lt 60 -and -not $online; $attempt++) {
    Start-Sleep -Seconds 2
    $inventory = gh api "repos/$Repository/actions/runners" | ConvertFrom-Json
    $online = [bool]($inventory.runners | Where-Object { $_.name -like "deviceguard-wsl-ephemeral-*" -and $_.status -eq "online" })
}
if (-not $online) { throw "Ephemeral runner did not come online" }
$dispatchFailure = $null
try {
    & "$PSScriptRoot/dispatch_full_evidence.ps1" -Repository $Repository -Ref $Ref -Output "ci-results/full-evidence-dispatch.json"
} catch {
    $dispatchFailure = $_
} finally {
    if (Get-Process -Id $runner.Id -ErrorAction SilentlyContinue) {
        Wait-Process -Id $runner.Id -Timeout 300 -ErrorAction Stop
    }
    $remaining = (gh api "repos/$Repository/actions/runners" | ConvertFrom-Json).runners | Where-Object { $_.name -like "deviceguard-wsl-ephemeral-*" }
    if ($remaining) { throw "Ephemeral runner remained registered after its single job" }
}
if ($dispatchFailure) { throw $dispatchFailure }
[ordered]@{ repository=$Repository; runner_version=$release.tag_name; checksum=$checksum; labels=@("deviceguard","rtx4090","wsl","evidence"); auto_deregistered=$true } | ConvertTo-Json | Set-Content -LiteralPath "ci-results/ephemeral-runner.json" -Encoding utf8
