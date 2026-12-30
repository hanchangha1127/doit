[CmdletBinding()]
param(
    [string]$ModelDir,
    [int]$Port = 8080,
    [switch]$Prepare,
    [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Set up the ROCm virtual environment first. See agent.md.' }
Push-Location -LiteralPath $PSScriptRoot
try {
    $modelArgs = @()
    if ($ModelDir) { $modelArgs = @('--model-dir', $ModelDir) }
    if ($Prepare) {
        & $python -u -m doit_dt prepare @modelArgs
        if ($LASTEXITCODE -ne 0) { throw 'Model preparation failed.' }
    }
    $browserFlag = if ($NoBrowser) { '--no-browser' } else { '--open-browser' }
    & $python -u server.py --port $Port $browserFlag @modelArgs
    if ($LASTEXITCODE -ne 0) { throw 'doit exited with an error.' }
} finally {
    Pop-Location
}
