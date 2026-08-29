$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = "python"
}

Write-Host "Using Python:" $python
& $python -c "import sys; print(sys.executable)"
& $python -m streamlit run streamlit_app.py
