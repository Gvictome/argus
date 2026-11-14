# Stops the processes started by lab\run_signup_demo.ps1 (by saved PID only).
$Root = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $Root "lab_data\console\pids.json"
if (-not (Test-Path $PidFile)) { Write-Host "[lab] nothing to stop"; exit 0 }
$pids = Get-Content $PidFile | ConvertFrom-Json
foreach ($name in $pids.PSObject.Properties.Name) {
    $id = $pids.$name
    # The PID file can be stale (reboot, crash) and PIDs get reused, so only
    # stop a process whose command line is one of ours.
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$id" -ErrorAction SilentlyContinue
    if ($proc -and $proc.CommandLine -match "lab\.console\.app|lab\.fake_node") {
        # /T: the venv python.exe is a launcher; take its interpreter child too.
        taskkill /PID $id /T /F | Out-Null
        Write-Host "[lab] stopped $name (pid $id)"
    } else {
        Write-Host "[lab] $name (pid $id) not running or not ours; left alone"
    }
}
Remove-Item $PidFile
