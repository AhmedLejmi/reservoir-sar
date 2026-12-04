$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".conda-env\python.exe"
if (Test-Path $python) {
    & $python scripts/build_dashboard.py
} elseif (-not (Test-Path "web\data\shasta.json")) {
    throw "The dashboard snapshot is missing. Create the project environment and run scripts/build_dashboard.py."
} else {
    Write-Host "Using the bundled, reproducible dashboard snapshot."
}
Write-Host ""
Write-Host "Dashboard URL: http://127.0.0.1:8000"
Write-Host "Press Ctrl+C to stop the server."
if (Test-Path $python) {
    & $python -m http.server 8000 --directory web
} else {
    py -3 -m http.server 8000 --directory web
}
