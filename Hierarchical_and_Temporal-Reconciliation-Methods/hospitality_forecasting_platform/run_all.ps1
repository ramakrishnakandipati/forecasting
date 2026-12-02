# Train, verify, then serve the API and the workbench.  Usage: .\run_all.ps1 [-SkipTests]
param([switch]$SkipTests)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not $env:HFP_API_PORT) { $env:HFP_API_PORT = "5000" }
if (-not $env:HFP_UI_PORT) { $env:HFP_UI_PORT = "8501" }

function Invoke-Step {
    & python @args
    if ($LASTEXITCODE -ne 0) { throw "step failed: python $args" }
}

Invoke-Step -m src.pipeline.train_predict
if (-not $SkipTests) {
    Invoke-Step -m pytest -q
    Invoke-Step tests/verify_e2e_playwright.py
}

$api = Start-Process python -ArgumentList "-m", "api.app" -PassThru -NoNewWindow
try {
    Write-Host "API     http://127.0.0.1:$($env:HFP_API_PORT)/apidocs/"
    Write-Host "UI      http://127.0.0.1:$($env:HFP_UI_PORT)"
    python -m streamlit run ui/streamlit_app.py --server.port $env:HFP_UI_PORT --server.address 127.0.0.1
} finally {
    Stop-Process -Id $api.Id -ErrorAction SilentlyContinue
}
