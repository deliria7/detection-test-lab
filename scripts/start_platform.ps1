param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$platformRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$platformPython = Join-Path $platformRoot '.venv\Scripts\python.exe'
$platformEntry = Join-Path $platformRoot 'scripts\serve_platform.py'
$platformState = Join-Path $platformRoot '.platform'
$platformUrl = 'http://127.0.0.1:8787'
function Test-PlatformReady {
    try {
        $platformHealth = Invoke-RestMethod -Uri "$platformUrl/api/health" -TimeoutSec 1
        return ($platformHealth.service -eq 'cv-detection-platform' -and $platformHealth.ready)
    } catch { return $false }
}
if (-not (Test-Path -LiteralPath $platformPython)) { throw 'Project Python environment is missing. See README.' }
if (-not (Test-Path -LiteralPath $platformEntry)) { throw 'Platform entry point is missing.' }
New-Item -ItemType Directory -Path $platformState -Force | Out-Null
if (-not (Test-PlatformReady)) {
    $platformProcess = Start-Process -FilePath $platformPython -ArgumentList @('-u', ('"{0}"' -f $platformEntry)) -WorkingDirectory $platformRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $platformState 'server.stdout.log') -RedirectStandardError (Join-Path $platformState 'server.stderr.log') -PassThru
    @{pid=$platformProcess.Id;url=$platformUrl;project_root=$platformRoot;started_at=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $platformState 'server.json') -Encoding UTF8
    $platformDeadline = [DateTime]::UtcNow.AddSeconds(30)
    while (-not (Test-PlatformReady)) {
        $platformProcess.Refresh()
        if ($platformProcess.HasExited) { throw "Platform did not start. See $platformState\server.stderr.log" }
        if ([DateTime]::UtcNow -ge $platformDeadline) { throw "Platform startup timed out. See $platformState\server.stderr.log" }
        Start-Sleep -Milliseconds 300
    }
}
Write-Output "Platform ready: $platformUrl"
if (-not $NoBrowser) { Start-Process $platformUrl }
