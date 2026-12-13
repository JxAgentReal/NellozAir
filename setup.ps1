[CmdletBinding()]
param([string]$ModelDirectory, [switch]$Speech, [switch]$Handwriting)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot 'personal-13\.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        & py -3.13 -m venv personal-13\.venv
        if ($LASTEXITCODE) {throw 'Install 64-bit Python 3.13 with the Windows Python launcher.'}
    }
    function Invoke-NellozSetupStep {
        & $python -B -X utf8 @args
        if ($LASTEXITCODE) {throw "Setup failed at $($args[0])"}
    }
    Invoke-NellozSetupStep -m pip install -r personal-13/requirements.txt -r NellozAir-FastPath/requirements.txt
    if ($ModelDirectory) {
        Invoke-NellozSetupStep models.py runtime --from-dir $ModelDirectory
    } else {
        Invoke-NellozSetupStep models.py runtime
    }
    Invoke-NellozSetupStep smoke.py
    if ($Speech) {
        Invoke-NellozSetupStep -m pip install -r NellozAir-FastPath/requirements-stt.txt
        Invoke-NellozSetupStep NellozAir-FastPath/speech_setup.py
    }
    if ($Handwriting) {Invoke-NellozSetupStep NellozAir-FastPath/model_setup.py}
    Write-Output 'Runtime ready. Configure your existing band with device.py before enabling InstantConnect.'
} finally { Pop-Location }

