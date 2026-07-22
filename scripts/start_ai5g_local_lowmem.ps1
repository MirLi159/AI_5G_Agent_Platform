param(
    [int]$Port = 8501,
    [double]$MemoryStopPercent = 85.0,
    [double]$MinimumAvailableGb = 2.0
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimeDir = Join-Path $projectRoot "data\runtime"
$pidPath = Join-Path $runtimeDir "streamlit.pid"
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

function Get-MemorySnapshot {
    $os = Get-CimInstance Win32_OperatingSystem
    $percent = [math]::Round(
        (($os.TotalVisibleMemorySize - $os.FreePhysicalMemory) / $os.TotalVisibleMemorySize) * 100,
        1
    )
    $availableGb = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    return @{ Percent = $percent; AvailableGb = $availableGb }
}

function Test-StreamlitHealth {
    try {
        $response = Invoke-WebRequest `
            -UseBasicParsing `
            -Uri "http://127.0.0.1:${Port}/_stcore/health" `
            -TimeoutSec 2
        return $response.StatusCode -eq 200
    }
    catch {
        return $false
    }
}

function Get-ListenerPid {
    $listener = netstat -ano -p TCP |
        Select-String -Pattern ":${Port}\s+.*LISTENING\s+(\d+)$" |
        Select-Object -First 1
    if ($listener -and $listener.Matches.Count -gt 0) {
        return [int]$listener.Matches[0].Groups[1].Value
    }
    return $null
}

function Test-AI5GStreamlitProcess([int]$ProcessId) {
    $candidate = Get-CimInstance `
        Win32_Process `
        -Filter "ProcessId = ${ProcessId}" `
        -ErrorAction SilentlyContinue
    if (-not $candidate) { return $false }
    $expectedPython = [System.IO.Path]::GetFullPath($python)
    $commandLine = [string]$candidate.CommandLine
    return (
        $candidate.Name -match '^python' -and
        $commandLine -match [regex]::Escape($expectedPython) -and
        $commandLine -match 'streamlit' -and
        $commandLine -match 'app\.py'
    )
}

if (Test-StreamlitHealth) {
    $existingPid = Get-ListenerPid
    if (-not $existingPid -or -not (Test-AI5GStreamlitProcess $existingPid)) {
        throw "Port ${Port} has a healthy endpoint, but it is not a verified AI_5G process."
    }
    New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null
    Set-Content -LiteralPath $pidPath -Value $existingPid
    Write-Host "AI_5G is already running at http://127.0.0.1:${Port} (PID ${existingPid})"
    exit 0
}

$memory = Get-MemorySnapshot
Write-Host "Memory preflight: $($memory.Percent)% used, $($memory.AvailableGb) GiB available."
if ($memory.Percent -ge $MemoryStopPercent -or $memory.AvailableGb -le $MinimumAvailableGb) {
    throw "Memory guard refused Streamlit startup."
}
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project Python was not found: ${python}"
}

New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$stdoutPath = Join-Path $runtimeDir "streamlit-${stamp}.out.log"
$stderrPath = Join-Path $runtimeDir "streamlit-${stamp}.err.log"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:OPENCV_FOR_THREADS_NUM = "1"

$process = Start-Process `
    -FilePath $python `
    -ArgumentList @(
        "-m", "streamlit", "run", "app.py",
        "--server.address", "0.0.0.0",
        "--server.port", "$Port",
        "--server.headless", "true"
    ) `
    -WorkingDirectory $projectRoot `
    -RedirectStandardOutput $stdoutPath `
    -RedirectStandardError $stderrPath `
    -WindowStyle Hidden `
    -PassThru

$deadline = (Get-Date).AddSeconds(30)
do {
    if ($process.HasExited) {
        $tail = Get-Content -LiteralPath $stderrPath -Tail 20 -ErrorAction SilentlyContinue
        throw "Streamlit exited during startup. $($tail -join ' | ')"
    }
    $memory = Get-MemorySnapshot
    if ($memory.Percent -ge $MemoryStopPercent -or $memory.AvailableGb -le $MinimumAvailableGb) {
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        throw "Memory guard stopped Streamlit startup."
    }
    if (Test-StreamlitHealth) { break }
    Start-Sleep -Seconds 1
} while ((Get-Date) -lt $deadline)

if (-not (Test-StreamlitHealth)) {
    Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    throw "Streamlit did not become healthy within 30 seconds."
}

$listenerPid = $process.Id
$resolvedPid = Get-ListenerPid
if ($resolvedPid) { $listenerPid = $resolvedPid }
Set-Content -LiteralPath $pidPath -Value $listenerPid
Write-Host "AI_5G started: http://127.0.0.1:${Port} (PID ${listenerPid})"
