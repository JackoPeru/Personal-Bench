param([switch]$BuildFrontend)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = (Get-Command python -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
if (-not $Python) { $Python = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe' }
if (-not (Test-Path -LiteralPath $Python)) { throw 'Python 3.12 non trovato. Installa Python 3.12 o aggiorna il PATH.' }
& $Python -m venv (Join-Path $Root '.venv')
if ($LASTEXITCODE -ne 0) { throw 'Creazione ambiente virtuale Python non riuscita.' }
$VenvPython = Join-Path $Root '.venv\Scripts\python.exe'
# pip can write harmless progress/warnings to stderr even after a successful
# installation. Under ErrorActionPreference=Stop PowerShell promotes native
# stderr to a NativeCommandError, aborting the script despite exit code 0.
# Treat the native exit code as authoritative, then restore strict handling
# for the remaining installer steps.
$OldActionPreference = $ErrorActionPreference
try {
    $ErrorActionPreference = 'Continue'
    & $VenvPython -m pip install -e '.[hardware,pdf]'
    $PipExit = $LASTEXITCODE
}
finally {
    $ErrorActionPreference = $OldActionPreference
}
if ($PipExit -ne 0) { throw 'Installazione dipendenze Python non riuscita.' }
if ($BuildFrontend) {
    $Npm = Get-Command npm -ErrorAction SilentlyContinue
    if (-not $Npm) { throw 'npm non disponibile. Installa Node.js/npm per compilare il frontend.' }
    Push-Location (Join-Path $Root 'frontend')
    try {
        & npm install
        if ($LASTEXITCODE -ne 0) { throw 'npm install non riuscito.' }
        & npm run build
        if ($LASTEXITCODE -ne 0) { throw 'npm run build non riuscito.' }
    }
    finally { Pop-Location }
}
Write-Output 'NOEMA-100 installato. Usa .\scripts\start.ps1 per avviare.'
