# Register a daily Windows Scheduled Task for production backup (ASCII only).
# Usage: powershell -ExecutionPolicy Bypass -File scripts\install_windows_backup_task.ps1 [-Time 03:30] [-TaskName DocqaProdBackup]
param(
    [string]$TaskName = "DocqaProdBackup",
    [string]$Time = "03:30"
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) {
    throw "uv not found in PATH; install uv first."
}
$Action = New-ScheduledTaskAction -Execute $uv -Argument "run --directory `"$RepoRoot`" python scripts/scheduled_backup.py" -WorkingDirectory $RepoRoot
$Trigger = New-ScheduledTaskTrigger -Daily -At $Time
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 2)
$Principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Principal $Principal -Force | Out-Null
Write-Output "Registered scheduled task $TaskName daily at $Time (repo: $RepoRoot)"
