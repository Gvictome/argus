# ARGUS lab: identity (familiar vs unfamiliar) prototype, desktop only.
#
#   powershell -ExecutionPolicy Bypass -File lab\run_identity_demo.ps1 [-Open] [-Refresh]
#
# 1. makes .venv-lab (system site packages + lab/requirements-lab.txt) if missing
# 2. fetches OSNet weights + exports ONNX + fetches vtest.avi into lab_data/
# 3. runs the demo at 14:00 and 02:30 (simulated clock) and the metrics
#
# First run: the YOLO detection pass is the slow part (a few minutes on an idle
# desktop CPU, much longer if the CPU is busy). It is cached in lab_data/identity/,
# so later runs take seconds. Touches nothing outside this worktree, opens no ports,
# and never contacts a node.
param([switch]$Open, [switch]$Refresh)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Py = Join-Path $Root ".venv-lab\Scripts\python.exe"
New-Item -ItemType Directory -Force lab_data | Out-Null

# Python logs to stderr; in Windows PowerShell 5.1 that is a terminating error
# under "Stop". Run native commands with "Continue" and check the exit code.
function Invoke-Native([string]$What, [string]$Log, [string[]]$CmdArgs) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $CmdArgs[0] $CmdArgs[1..($CmdArgs.Length - 1)] *> $Log } finally { $ErrorActionPreference = $prev }
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE); see $Log" }
}

if (-not (Test-Path $Py)) {
    Write-Host "[lab] creating .venv-lab (one time)..."
    Invoke-Native "venv" "lab_data\setup.log" @("python", "-m", "venv", "--system-site-packages", ".venv-lab")
    Invoke-Native "pip install" "lab_data\setup.log" @($Py, "-m", "pip", "install", "-q", "-r", "lab\requirements-lab.txt")
}

Write-Host "[lab] fetching weights / footage (skips what is present)..."
Invoke-Native "fetch" "lab_data\fetch.log" @($Py, "-m", "lab.fetch_reid_weights")
Get-Content lab_data\fetch.log | Select-String "\[fetch\][^\r\n]*KB" | ForEach-Object { Write-Host "       $($_.Matches[0].Value)" }

if ($Refresh) { Remove-Item -Force -ErrorAction SilentlyContinue lab_data\identity\cache_*.npz }

foreach ($clock in @("14:00", "02:30")) {
    Write-Host "[lab] identity demo, simulated clock $clock ..."
    $tag = $clock.Replace(":", "")
    Invoke-Native "identity demo $clock" "lab_data\identity_demo_$tag.log" @($Py, "-m", "lab.identity_demo", "--clock", $clock)
    $s = Get-Content "lab_data\identity\run_$tag\summary.json" | ConvertFrom-Json
    Write-Host ("       {0} events: {1} familiar, {2} unfamiliar | low {3}  medium {4}  high {5}" -f `
        $s.events, $s.familiar, $s.unfamiliar, $s.levels.low, $s.levels.medium, $s.levels.high)
}

Write-Host "[lab] metrics..."
Invoke-Native "metrics" "lab_data\identity_metrics.log" @($Py, "-m", "lab.identity_metrics")

Write-Host ""
Write-Host "[lab] done. Show:"
Write-Host "   video (night):  lab_data\identity\run_0230\annotated.mp4"
Write-Host "   video (day):    lab_data\identity\run_1400\annotated.mp4"
Write-Host "   screenshots:    lab_data\identity\run_0230\shot_*.jpg"
Write-Host "   metrics:        docs\lab\identity_metrics.md  (+ identity_roc.png)"
Write-Host "   events for the console: lab_data\identity\run_0230\events.jsonl"
if ($Open) { Invoke-Item lab_data\identity\run_0230\annotated.mp4 }
