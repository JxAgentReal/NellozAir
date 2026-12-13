param([ValidateSet('Enable', 'Disable', 'Status')][string]$Mode = 'Status')

$ErrorActionPreference = 'Stop'
$taskName = 'NellozAir - InstantConnect'
$task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
$stopFile = Join-Path $PSScriptRoot 'nelloz-auto.stop'

if ($Mode -eq 'Status') {
    if ($task) { $task | Select-Object TaskName, State }
    return
}
if ($Mode -eq 'Disable') {
    if ($task) {
        New-Item -ItemType File -Path $stopFile -Force | Out-Null
        Disable-ScheduledTask -TaskName $taskName | Out-Null
    }
    return
}

$python = Join-Path $PSScriptRoot 'personal-13/.venv/Scripts/pythonw.exe'
if (-not (Test-Path -LiteralPath $python)) {throw 'Run setup first.'}
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'local/device.json'))) {throw 'Configure device.py first.'}
if (Get-ScheduledTask -TaskName 'Nelloz Neural Language - Hintergrund' -ErrorAction SilentlyContinue | Where-Object State -ne 'Disabled') {throw 'An earlier Nelloz service owns this adapter. Disable it before installing a second service.'}
& (Join-Path $PSScriptRoot 'personal-13/.venv/Scripts/python.exe') -B (Join-Path $PSScriptRoot 'models.py') runtime --verify
if ($LASTEXITCODE) {throw 'Runtime verification failed.'}
$launcher = Join-Path $PSScriptRoot 'nelloz-autostart.py'
$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
if (-not (Test-Path -LiteralPath $launcher -PathType Leaf)) { throw 'Background launcher missing.' }
if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile }
$action = New-ScheduledTaskAction -Execute $python -Argument ('-B "' + $launcher + '"') -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $account
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$settingArgs = @{
    MultipleInstances = 'IgnoreNew'
    StartWhenAvailable = $true
    AllowStartIfOnBatteries = $true
    DontStopIfGoingOnBatteries = $true
    ExecutionTimeLimit = [TimeSpan]::Zero
    RestartCount = 3
    RestartInterval = [TimeSpan]::FromMinutes(1)
}
$settings = New-ScheduledTaskSettingsSet @settingArgs
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'Starts NellozAir when the configured band becomes available.' -Force | Out-Null
Start-ScheduledTask -TaskName $taskName
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State
