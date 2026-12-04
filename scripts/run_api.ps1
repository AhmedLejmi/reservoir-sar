$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".conda-env\python.exe"
if (-not (Test-Path $python)) {
    throw "Project environment not found: $python`nCreate it with: conda env create --prefix .\.conda-env --file environment.yml"
}
Write-Host ""
Write-Host "API URL: http://127.0.0.1:8080"
Write-Host "Interactive docs: http://127.0.0.1:8080/docs"
Write-Host "Press Ctrl+C to stop the server."
& $python -m uvicorn reservoir_sar.serve:app --host 127.0.0.1 --port 8080
