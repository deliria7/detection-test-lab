$ErrorActionPreference = 'Stop'
$platformRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$platformUrl = 'http://127.0.0.1:8787'
try { $platformHealth = Invoke-RestMethod -Uri "$platformUrl/api/health" -TimeoutSec 2 }
catch { Write-Output 'Platform is already stopped.'; exit 0 }
if ($platformHealth.service -ne 'cv-detection-platform') { throw 'Port 8787 belongs to another service; nothing was stopped.' }
Invoke-RestMethod -Method Post -Uri "$platformUrl/api/shutdown" -TimeoutSec 5 | Out-Null
$platformDeadline = [DateTime]::UtcNow.AddSeconds(25)
while ([DateTime]::UtcNow -lt $platformDeadline) {
    Start-Sleep -Milliseconds 300
    try { $platformHealth = Invoke-RestMethod -Uri "$platformUrl/api/health" -TimeoutSec 1 }
    catch {
        $platformPidFile=Join-Path $platformRoot '.platform\server.json'
        if (Test-Path -LiteralPath $platformPidFile) { Remove-Item -LiteralPath $platformPidFile }
        Write-Output 'Platform stopped.'
        exit 0
    }
}
throw 'Shutdown is still in progress. Check .platform logs before restarting.'
