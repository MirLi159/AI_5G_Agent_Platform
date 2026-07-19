param(
    [string]$FfmpegPath = "D:\ffmpeg\bin\ffmpeg.exe",
    [string]$MediaMtxPath = "D:\MediaMTX\mediamtx.exe",
    [int]$Width = 640,
    [int]$Height = 360,
    [int]$FrameRate = 10,
    [int]$BitrateKbps = 600,
    [double]$MemoryStopPercent = 93.0
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runtimeDir = Join-Path $projectRoot "data\runtime"
$reportsDir = Join-Path $projectRoot "reports"
$configPath = Join-Path $projectRoot "config\mediamtx.virtual.yml"
$stopScript = Join-Path $PSScriptRoot "stop_virtual_camera.ps1"
$rtspUrl = "rtsp://127.0.0.1:8554/ai5g-camera"
$hlsUrl = "http://127.0.0.1:8888/ai5g-camera/index.m3u8"
$apiUrl = "http://127.0.0.1:9997/v3/paths/list"

function Get-HostMemoryPercent {
    $os = Get-CimInstance Win32_OperatingSystem
    return [math]::Round(
        (($os.TotalVisibleMemorySize - $os.FreePhysicalMemory) / $os.TotalVisibleMemorySize) * 100,
        1
    )
}

function Test-TcpPort {
    param([string]$HostName, [int]$Port, [int]$TimeoutMs = 500)
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $result = $client.BeginConnect($HostName, $Port, $null, $null)
        if (-not $result.AsyncWaitHandle.WaitOne($TimeoutMs)) { return $false }
        $client.EndConnect($result)
        return $true
    }
    catch {
        return $false
    }
    finally {
        $client.Dispose()
    }
}

function Stop-OnFailure {
    & $stopScript -ProjectRoot $projectRoot | Out-Null
}

foreach ($requiredPath in @($FfmpegPath, $MediaMtxPath, $configPath, $stopScript)) {
    if (-not (Test-Path -LiteralPath $requiredPath)) {
        throw "Required virtual-camera file not found: $requiredPath"
    }
}

if ($Width -lt 320 -or $Height -lt 180 -or $FrameRate -lt 1 -or $BitrateKbps -lt 100) {
    throw "Width, height, frame rate, or bitrate is below the supported minimum."
}

New-Item -ItemType Directory -Force -Path $runtimeDir, $reportsDir | Out-Null
& $stopScript -ProjectRoot $projectRoot | Out-Null

$memoryBefore = Get-HostMemoryPercent
if ($memoryBefore -ge $MemoryStopPercent) {
    throw "Host memory is ${memoryBefore}%; virtual camera was not started."
}

$mediaOut = Join-Path $reportsDir "virtual_camera_mediamtx.out.log"
$mediaErr = Join-Path $reportsDir "virtual_camera_mediamtx.err.log"
$ffmpegOut = Join-Path $reportsDir "virtual_camera_ffmpeg.out.log"
$ffmpegErr = Join-Path $reportsDir "virtual_camera_ffmpeg.err.log"
Remove-Item -LiteralPath $mediaOut, $mediaErr, $ffmpegOut, $ffmpegErr -Force -ErrorAction SilentlyContinue

$mediaProcess = Start-Process -FilePath $MediaMtxPath `
    -ArgumentList @($configPath) `
    -WorkingDirectory (Split-Path -Parent $MediaMtxPath) `
    -RedirectStandardOutput $mediaOut `
    -RedirectStandardError $mediaErr `
    -WindowStyle Hidden `
    -PassThru
$mediaProcess.Id | Set-Content -LiteralPath (Join-Path $runtimeDir "mediamtx.pid")

$mediaDeadline = (Get-Date).AddSeconds(15)
do {
    if ($mediaProcess.HasExited) {
        Stop-OnFailure
        throw "MediaMTX exited during startup. See $mediaErr"
    }
    if (Test-TcpPort -HostName "127.0.0.1" -Port 8554) { break }
    Start-Sleep -Milliseconds 250
} while ((Get-Date) -lt $mediaDeadline)

if (-not (Test-TcpPort -HostName "127.0.0.1" -Port 8554)) {
    Stop-OnFailure
    throw "MediaMTX RTSP port did not become ready."
}

$ffmpegArgs = @(
    "-hide_banner", "-loglevel", "warning",
    "-re", "-f", "lavfi",
    "-i", "testsrc2=size=${Width}x${Height}:rate=${FrameRate}",
    "-an", "-c:v", "libx264",
    "-preset", "ultrafast", "-tune", "zerolatency",
    "-pix_fmt", "yuv420p",
    "-g", ($FrameRate * 2), "-keyint_min", ($FrameRate * 2), "-sc_threshold", "0",
    "-b:v", "${BitrateKbps}k", "-maxrate", "${BitrateKbps}k",
    "-bufsize", "$(2 * $BitrateKbps)k",
    "-rtsp_transport", "tcp", "-f", "rtsp", $rtspUrl
)
$ffmpegProcess = Start-Process -FilePath $FfmpegPath `
    -ArgumentList $ffmpegArgs `
    -WorkingDirectory $projectRoot `
    -RedirectStandardOutput $ffmpegOut `
    -RedirectStandardError $ffmpegErr `
    -WindowStyle Hidden `
    -PassThru
$ffmpegProcess.Id | Set-Content -LiteralPath (Join-Path $runtimeDir "ffmpeg.pid")

$probePath = Join-Path (Split-Path -Parent $FfmpegPath) "ffprobe.exe"
$probeOut = Join-Path $runtimeDir "ffprobe.json"
$probeErr = Join-Path $runtimeDir "ffprobe.err.log"
$streamReady = $false
$streamDeadline = (Get-Date).AddSeconds(20)
do {
    if ($ffmpegProcess.HasExited) {
        Stop-OnFailure
        throw "FFmpeg exited during startup. See $ffmpegErr"
    }
    Remove-Item -LiteralPath $probeOut, $probeErr -Force -ErrorAction SilentlyContinue
    $probe = Start-Process -FilePath $probePath `
        -ArgumentList @(
            "-v", "error", "-rtsp_transport", "tcp", "-select_streams", "v:0",
            "-read_intervals", "%+#1",
            "-show_entries", "stream=codec_name,width,height,r_frame_rate",
            "-of", "json", $rtspUrl
        ) `
        -RedirectStandardOutput $probeOut `
        -RedirectStandardError $probeErr `
        -WindowStyle Hidden `
        -PassThru
    $probe.WaitForExit(5000) | Out-Null
    if (-not $probe.HasExited) {
        Stop-Process -Id $probe.Id -Force
        $probe.WaitForExit(2000) | Out-Null
    }
    if (Test-Path -LiteralPath $probeOut) {
        try {
            $probePayload = Get-Content -LiteralPath $probeOut -Raw | ConvertFrom-Json
            $videoStream = @($probePayload.streams) | Select-Object -First 1
            $streamReady = $videoStream.codec_name -eq "h264" -and
                [int]$videoStream.width -eq $Width -and
                [int]$videoStream.height -eq $Height
        }
        catch {
            $streamReady = $false
        }
    }
    if ($streamReady) { break }
    Start-Sleep -Milliseconds 500
} while ((Get-Date) -lt $streamDeadline)

if (-not $streamReady) {
    Stop-OnFailure
    throw "RTSP stream did not pass ffprobe validation. See $probeErr"
}

$memoryAfter = Get-HostMemoryPercent
if ($memoryAfter -ge $MemoryStopPercent) {
    Stop-OnFailure
    throw "Host memory reached ${memoryAfter}%; virtual camera was stopped."
}

$status = [ordered]@{
    component = "ai5g_virtual_camera"
    state = "running"
    started_at = (Get-Date).ToUniversalTime().ToString("o")
    mediamtx_pid = $mediaProcess.Id
    ffmpeg_pid = $ffmpegProcess.Id
    rtsp_url = $rtspUrl
    hls_url = $hlsUrl
    api_url = $apiUrl
    width = $Width
    height = $Height
    frame_rate = $FrameRate
    bitrate_kbps = $BitrateKbps
    memory_before_percent = $memoryBefore
    memory_after_percent = $memoryAfter
    memory_stop_percent = $MemoryStopPercent
}
$status | ConvertTo-Json -Depth 5 | Set-Content `
    -LiteralPath (Join-Path $runtimeDir "virtual_camera_status.json") -Encoding UTF8

Write-Host "AI_5G virtual camera started."
Write-Host "RTSP: $rtspUrl"
Write-Host "HLS:  $hlsUrl"
Write-Host "Host memory: ${memoryAfter}% (stop threshold: ${MemoryStopPercent}%)."
