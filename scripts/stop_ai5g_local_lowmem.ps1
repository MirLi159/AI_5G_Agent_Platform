param([int]$Port = 8501)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$pidPath = Join-Path $projectRoot "data\runtime\streamlit.pid"
$candidatePids = @()
if (Test-Path -LiteralPath $pidPath) {
    $storedPid = Get-Content -LiteralPath $pidPath -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($storedPid -match '^\d+$') { $candidatePids += [int]$storedPid }
}
$listener = netstat -ano -p TCP |
    Select-String -Pattern ":${Port}\s+.*LISTENING\s+(\d+)$" |
    Select-Object -First 1
if ($listener -and $listener.Matches.Count -gt 0) {
    $candidatePids += [int]$listener.Matches[0].Groups[1].Value
}

foreach ($processId in ($candidatePids | Select-Object -Unique)) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = ${processId}" -ErrorAction SilentlyContinue
    if (-not $process) { continue }
    $commandLine = [string]$process.CommandLine
    if ($process.Name -match '^python' -and $commandLine -match 'streamlit' -and $commandLine -match 'app\.py') {
        Stop-Process -Id $processId -Force
        Write-Host "Stopped AI_5G Streamlit process ${processId}."
    }
    else {
        Write-Warning "PID ${processId} was not an AI_5G Streamlit process and was not stopped."
    }
}
Remove-Item -LiteralPath $pidPath -Force -ErrorAction SilentlyContinue

