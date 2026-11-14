# ARGUS lab: cloud console with sign-up, claim-code node onboarding and the
# identity lab view, plus a simulated node. Plain processes, lab port only.
#
#   powershell -ExecutionPolicy Bypass -File lab\run_signup_demo.ps1 [-Port 8150] [-Manual] [-NoBrowser]
#
#   default : seeds a demo account, claims a fake node with a fresh code and
#             replays the identity demo's events into it (hands-free)
#   -Manual : only starts the console; you sign up and click "Add node"
#             yourself, then paste the shown command in a second terminal
#
# Stop with: powershell -ExecutionPolicy Bypass -File lab\stop_signup_demo.ps1
# Own DB (lab_data\console\console.db), binds 127.0.0.1 only, refuses to start
# if the port is taken. Never contacts the real nodes.
param([int]$Port = 8150, [switch]$Manual, [switch]$NoBrowser)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if ($Port -lt 8100 -or $Port -gt 8199) { throw "lab ports are 8100-8199; got $Port" }
$busy = netstat -ano | Select-String -Pattern "[:.]$Port\s+.*LISTENING"
if ($busy) { throw "port $Port is already in use:`n$busy`nPick another with -Port 81xx." }

$Py = Join-Path $Root ".venv-lab\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }   # console + fake node need no lab extras

$Data = Join-Path $Root "lab_data\console"
New-Item -ItemType Directory -Force $Data | Out-Null
$env:ARGUS_LAB_DB = Join-Path $Data "console.db"
$Url = "http://127.0.0.1:$Port"

Write-Host "[lab] starting console on $Url (DB $env:ARGUS_LAB_DB)"
$console = Start-Process -FilePath $Py -PassThru -WindowStyle Hidden `
    -ArgumentList "-m", "uvicorn", "--factory", "lab.console.app:create_app", "--host", "127.0.0.1", "--port", "$Port" `
    -RedirectStandardOutput "$Data\console.out.log" -RedirectStandardError "$Data\console.err.log"
$pids = @{ console = $console.Id }
$pids | ConvertTo-Json | Set-Content "$Data\pids.json"

$up = $false
foreach ($i in 1..40) {
    Start-Sleep -Milliseconds 500
    try { Invoke-RestMethod "$Url/api/health" -TimeoutSec 2 | Out-Null; $up = $true; break } catch {}
}
if (-not $up) { throw "console did not come up; see $Data\console.err.log" }

if (-not $Manual) {
    $ErrorActionPreference = "Continue"   # native stderr is not fatal in PS 5.1
    $seed = & $Py -m lab.demo_seed --console $Url 2>$null | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or -not $seed.code) { throw "demo seeding failed" }
    Write-Host "[lab] demo account: $($seed.email) / $($seed.password)"
    Write-Host "[lab] claim code $($seed.code) -> fake node 'lab-node-1'"
    $node = Start-Process -FilePath $Py -PassThru -WindowStyle Hidden `
        -ArgumentList "-m", "lab.fake_node", "--console", $Url, "--code", $seed.code, "--name", "lab-node-1", "--pace", "1.5" `
        -RedirectStandardOutput "$Data\fake_node.out.log" -RedirectStandardError "$Data\fake_node.err.log"
    $pids.node = $node.Id
    $pids | ConvertTo-Json | Set-Content "$Data\pids.json"
}

Write-Host ""
Write-Host "[lab] console: $Url"
if ($Manual) {
    Write-Host "      sign up, Nodes > + Add node, then run the shown command in a second terminal"
} else {
    Write-Host "      sign in with the demo account above; Nodes shows lab-node-1 online,"
    Write-Host "      Identity (lab) fills with events over ~15 s"
}
Write-Host "[lab] stop:    powershell -ExecutionPolicy Bypass -File lab\stop_signup_demo.ps1"
if (-not $NoBrowser) { Start-Process $Url }
