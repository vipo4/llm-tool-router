$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$VenvPath = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"
$Requirements = Join-Path $ProjectRoot "requirements.txt"

$PythonCmd = $null
if (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonCmd = @("python")
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $PythonCmd = @("py", "-3")
} else {
    throw "Python 3 not found in PATH. Install Python 3.10+ and re-run."
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "Creating virtual environment: $VenvPath"
    if ($PythonCmd.Count -eq 2) {
        & $PythonCmd[0] $PythonCmd[1] -m venv $VenvPath
    } else {
        & $PythonCmd[0] -m venv $VenvPath
    }
} else {
    Write-Host "Reusing virtual environment: $VenvPath"
}

Write-Host "Python:"
& $VenvPython --version

Write-Host "Upgrading pip..."
& $VenvPython -m pip install --upgrade pip

Write-Host "Installing base requirements..."
& $VenvPython -m pip install -r $Requirements

Write-Host "Environment is ready."
Write-Host "Activate with: .\.venv\Scripts\Activate.ps1"
