$ErrorActionPreference = "Stop"

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $venvPython)) {
    $basePython = $null
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCommand) {
        $basePython = $pythonCommand.Source
    }

    if (-not $basePython) {
        $pythonRoot = Join-Path $env:LocalAppData "Programs\Python"
        if (Test-Path -LiteralPath $pythonRoot) {
            $basePython = Get-ChildItem -LiteralPath $pythonRoot -Filter python.exe -Recurse |
                Where-Object { $_.FullName -notmatch '\\Scripts\\' } |
                Sort-Object FullName -Descending |
                Select-Object -First 1 -ExpandProperty FullName
        }
    }

    if (-not $basePython) {
        Write-Error "Python 3.11 or newer was not found. Install Python from python.org, then run this launcher again."
    }

    Write-Host "Preparing Dental Model Builder for its first run..." -ForegroundColor Cyan
    & $basePython -m venv (Join-Path $PSScriptRoot ".venv")
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Could not create the local Python environment."
    }

    & $venvPython -m pip install -e $PSScriptRoot
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Could not install the application libraries. Check your internet connection and try again."
    }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $venvPython -m dental_model_builder
    $appExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $appExitCode
