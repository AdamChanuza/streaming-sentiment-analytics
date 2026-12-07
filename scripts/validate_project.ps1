param([switch]$VerifyReferenceModels)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = if ($env:PYTHON_EXE) { $env:PYTHON_EXE } else { 'python' }
Push-Location $root
try {
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
    & $python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Contract tests failed.' }
    if ($VerifyReferenceModels) {
        & $python scripts/verify_models.py
        if ($LASTEXITCODE -ne 0) { throw 'Artifact verification failed.' }
    }
} finally {
    Pop-Location
}
