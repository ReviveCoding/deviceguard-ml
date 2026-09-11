[CmdletBinding()]
param(
    [string]$Repository = "ReviveCoding/deviceguard-ml",
    [string]$Ref = "main",
    [string]$Output = "ci-results/full-evidence-dispatch.json"
)
$ErrorActionPreference = "Stop"
$repo = gh repo view $Repository --json visibility,nameWithOwner | ConvertFrom-Json
if ($repo.nameWithOwner -ne $Repository -or $repo.visibility -ne "PRIVATE") { throw "Canonical private repository check failed" }
$started = [DateTime]::UtcNow
gh workflow run full-evidence.yml --repo $Repository --ref $Ref
$run = $null
for ($attempt = 0; $attempt -lt 60 -and -not $run; $attempt++) {
    Start-Sleep -Seconds 2
    $runs = gh run list --repo $Repository --workflow full-evidence.yml --event workflow_dispatch --limit 10 --json databaseId,createdAt,headBranch,status | ConvertFrom-Json
    $run = $runs | Where-Object { [DateTime]$_.createdAt -ge $started.AddSeconds(-5) -and $_.headBranch -eq $Ref } | Sort-Object createdAt -Descending | Select-Object -First 1
}
if (-not $run) { throw "Dispatched workflow run was not found" }
gh run watch $run.databaseId --repo $Repository --exit-status
$detail = gh run view $run.databaseId --repo $Repository --json databaseId,headSha,status,conclusion,jobs,url | ConvertFrom-Json
$summary = [ordered]@{ repository=$Repository; ref=$Ref; run_id=$detail.databaseId; head_sha=$detail.headSha; status=$detail.status; conclusion=$detail.conclusion; url=$detail.url; jobs=$detail.jobs }
$target = [IO.Path]::GetFullPath($Output); New-Item -ItemType Directory -Force -Path ([IO.Path]::GetDirectoryName($target)) | Out-Null
$summary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $target -Encoding utf8
if ($detail.conclusion -ne "success") { throw "Full Evidence did not pass" }
$summary | ConvertTo-Json -Depth 8
