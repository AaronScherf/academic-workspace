<#
Overnight metadata audit: the slow part that the daytime audit skips.

The daytime audit (reconcile_needs_manual, or `python -m tools.audit_metadata`) identifies loose papers only by a DOI
printed in the paper. This run adds `--deep-match`, which also searches titles in OpenAlex and Crossref for loose
papers that print no DOI. That takes minutes per unfindable paper, so it is bounded per paper and by -MaxMinutes in
total; papers not reached are retried the next night. Anything it cannot identify stays in the review queue
(.discovery/loose_review.json). Nothing is adopted without the text check in loose_match.py.

Run it from Task Scheduler (see the discovery README, "Overnight audit"), never at the same time as a daytime
reconcile or audit: both write the discovery manifest.

  powershell -NoProfile -File tools\run_overnight_audit.ps1 -Python .venv\Scripts\python.exe -LogDirectory $env:LOCALAPPDATA\OvernightAudit
#>
param(
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$LogDirectory,
    [int]$MaxMinutes = 180
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $LogDirectory | Out-Null
$log = Join-Path $LogDirectory ("audit-" + (Get-Date -Format "yyyy-MM-dd-HHmm") + ".log")
Set-Location (Split-Path -Parent $PSScriptRoot)   # academic-rag-model/, so `-m tools.audit_metadata` resolves
& $Python -m tools.audit_metadata --deep-match --loose-max-minutes $MaxMinutes *> $log
exit $LASTEXITCODE
