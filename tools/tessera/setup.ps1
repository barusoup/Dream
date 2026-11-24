<#
.SYNOPSIS
  Install the optional Tessera sprite-generation runtime for Dream Studio.

.DESCRIPTION
  Reuses a Python that already has PyTorch (installing only the missing small
  dependencies), or creates a local virtual environment under
  tools/tessera/.venv when no PyTorch installation exists. Pre-downloads the
  Tessera-small checkpoint unless -SkipModel is given.

.PARAMETER Cpu
  Install the CPU build of PyTorch when a new environment is created.

.PARAMETER SkipModel
  Do not pre-download the checkpoint; the worker downloads it on first use.

.PARAMETER PythonExe
  Use this interpreter instead of auto-detecting one.

.EXAMPLE
  pwsh -File tools\tessera\setup.ps1
#>
param(
    [switch]$Cpu,
    [switch]$SkipModel,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $here ".venv"
$venvPython = Join-Path $venv "Scripts\python.exe"
$requirements = Join-Path $here "requirements.txt"

function Test-Code {
    param([string]$Exe, [string[]]$Prefix, [string]$Code)
    & $Exe @Prefix -c $Code *> $null
    return $LASTEXITCODE -eq 0
}

function Test-Runtime {
    param([string]$Exe, [string[]]$Prefix)
    return Test-Code $Exe $Prefix "import torch, transformers, huggingface_hub, numpy, PIL"
}

function Test-Torch {
    param([string]$Exe, [string[]]$Prefix)
    return Test-Code $Exe $Prefix "import torch"
}

# Candidate interpreters, in priority order. A launcher is kept with its
# arguments so `py -3.12` can be invoked as one candidate.
$candidates = @()
if ($PythonExe) { $candidates += ,@($PythonExe, @()) }
if (Get-Command py -ErrorAction SilentlyContinue) {
    if (Test-Code "py" @("-3.12") "import sys") {
        $candidates += ,@("py", @("-3.12"))
    }}
$candidates += ,@("python", @())
$candidates += ,@("python3", @())

$runtime = $null
$withTorch = $null
foreach ($candidate in $candidates) {
    $exe = $candidate[0]
    $prefix = @($candidate[1])
    if (-not (Test-Code $exe $prefix "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)")) {
        continue
    }
    if (-not $withTorch -and (Test-Torch $exe $prefix)) {
        $withTorch = $candidate
    }
    if (Test-Runtime $exe $prefix) {
        $runtime = $candidate
        Write-Host "Using existing Python at $exe"
        break
    }
}

$usingVenv = $false
if (-not $runtime -and $withTorch) {
    # PyTorch is already here; add just the small missing dependencies to that
    # interpreter instead of downloading a second copy of torch into a venv.
    $runtime = $withTorch
    $exe = $runtime[0]
    $prefix = @($runtime[1])
    Write-Host "Using existing Python at $exe"
    Write-Host "Installing the missing Tessera dependencies..."
    & $exe @prefix -m pip install --user -r $requirements
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
}

if (-not $runtime) {
    $base = $null
    foreach ($candidate in $candidates) {
        $candidatePrefix = @($candidate[1])
        if (Test-Code $candidate[0] $candidatePrefix "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)") {
            $base = $candidate
            break
        }
    }
    if (-not $base) {
        throw "Python 3.10+ was not found. Install Python 3.12 from python.org and run this script again."
    }
    Write-Host "Creating virtual environment in $venv"
    $basePrefix = @($base[1])
    & $base[0] @basePrefix -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
    $runtime = @($venvPython, @())
    $usingVenv = $true

    Write-Host "Installing pip and the Python dependencies..."
    & $venvPython -m pip install --upgrade pip
    & $venvPython -m pip install -r $requirements
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }

    $hasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    if (-not $Cpu -and $hasNvidia) {
        Write-Host "Installing PyTorch with CUDA 12.8 support..."
        & $venvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    } else {
        Write-Host "Installing CPU PyTorch..."
        & $venvPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    }
    if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }
}

$exe = $runtime[0]
$prefix = @($runtime[1])
if (-not $SkipModel) {
    Write-Host "Downloading Tessera-small (about 95 MB, once)..."
    & $exe @prefix -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('thejagstudio/tessera-small', 'tessera-small-fp16.pt'))"
    if ($LASTEXITCODE -ne 0) { throw "Checkpoint download failed." }
}

Write-Host ""
Write-Host "Tessera runtime ready."
if ($usingVenv) {
    Write-Host "Environment: $venv"
} else {
    Write-Host "Environment: existing Python at $exe"
}
Write-Host "Open Dream Studio -> Assets -> Sprite Studio and generate a sprite."
Write-Host ""
Write-Host "Tessera is CC BY-NC 4.0: non-commercial use only."
