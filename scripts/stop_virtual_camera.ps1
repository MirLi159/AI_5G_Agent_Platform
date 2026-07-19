param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
$runtimeDir = Join-Path $ProjectRoot "data\runtime"
$statusPath = Join-Path $runtimeDir "virtual_camera_status.json"

function Stop-ManagedProcess {
    param(
        [Parameter(Mandatory = $true)]
        [string]$PidPath,
        [Parameter(Mandatory = $true)]
        [string]$ExpectedName
    )

    if (-not (Test-Path -LiteralPath $PidPath)) { return }
    $processId = [int](Get-Content -LiteralPath $PidPath -Raw)
    $process = Get-Process -Id $processId -ErrorAction SilentlyContinue
    if ($process -and $process.ProcessName -ieq $ExpectedName) {
        Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
        $process.WaitForExit(5000) | Out-Null
    }
    Remove-Item -LiteralPath $PidPath -Force -ErrorAction SilentlyContinue
}

Stop-ManagedProcess -PidPath (Join-Path $runtimeDir "ffmpeg.pid") -ExpectedName "ffmpeg"
Stop-ManagedProcess -PidPath (Join-Path $runtimeDir "mediamtx.pid") -ExpectedName "mediamtx"

if (Test-Path -LiteralPath $statusPath) {
    try {
        $status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
        $status.state = "stopped"
        $status | Add-Member -NotePropertyName "stopped_at" `
            -NotePropertyValue (Get-Date).ToUniversalTime().ToString("o") -Force
        $status | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $statusPath -Encoding UTF8
    }
    catch {
        Write-Warning "Could not update virtual camera status: $($_.Exception.Message)"
    }
}

Write-Host "AI_5G virtual camera stopped."
