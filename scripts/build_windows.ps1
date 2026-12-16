<#
.SYNOPSIS
  Release build for Windows 10/11 (x64 or ARM64).

.DESCRIPTION
  Produces in dist\:
    wheels\biowave_core-*.whl            the native extension for the Python apps (installed into code\.venv)
    biowave_mouse-windows-<arch>.exe     the standalone Rust mouse controller
    biowave_mouse-onnx-windows-<arch>.exe  the same with ONNX Runtime (only with -Onnx)
    SHA256SUMS
  and runs the Rust and Python test suites against the installed wheel.

  Needs Rust (https://rustup.rs, MSVC toolchain) and the Visual Studio Build Tools
  ("Desktop development with C++").

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
  powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -Onnx -E2E
#>
[CmdletBinding()]
param(
  [switch]$Onnx,        # also build the ONNX variant of biowave_mouse (downloads ONNX Runtime once)
  [switch]$SkipTests,   # build only
  [switch]$E2E,         # also run the end-to-end mouse check (about 20 s)
  [string]$Python = ""  # Python to build the wheel for (default: code\.venv\Scripts\python.exe; created if missing)
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Dist = Join-Path $Root "dist"
$DefaultPy = Join-Path $Root "code\.venv\Scripts\python.exe"
if (-not $Python) { $Python = $DefaultPy }

function Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Die($msg) { Write-Host "error: $msg" -ForegroundColor Red; exit 1 }
# Run a native command and stop on a non-zero exit code ($ErrorActionPreference does not cover them).
# A plain (non-advanced) function, so arguments such as -m and -c reach the program untouched.
function Run {
  $exe = $args[0]
  $rest = @($args | Select-Object -Skip 1)
  & $exe @rest
  if ($LASTEXITCODE -ne 0) { Die "$exe $($rest -join ' ') failed (exit $LASTEXITCODE)" }
}

if ($env:OS -ne "Windows_NT") { Die "this script is for Windows; use scripts/build_macos.sh on macOS" }
$Arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }

# --- toolchain -----------------------------------------------------------------------------
Step "Checking the toolchain"
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
  $cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
  if (Test-Path (Join-Path $cargoBin "cargo.exe")) { $env:Path = "$cargoBin;$env:Path" }
}
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { Die "Rust is not installed: https://rustup.rs (then open a new terminal)" }
Run cargo --version
$toolchain = (& rustup show active-toolchain) -join " "
if ($toolchain -notmatch "msvc") { Write-Warning "active Rust toolchain is '$toolchain'; the MSVC toolchain is recommended (rustup default stable-msvc)" }

if (-not (Test-Path $Python)) {
  if ($Python -ne $DefaultPy) { Die "Python not found: $Python" }
  Step "Creating code\.venv"
  $sysPy = Get-Command py -ErrorAction SilentlyContinue
  if ($sysPy) { Run py -3 -m venv (Join-Path $Root "code\.venv") }
  else { Run python -m venv (Join-Path $Root "code\.venv") }
  Run $Python -m pip install --upgrade pip
  Run $Python -m pip install -r (Join-Path $Root "requirements.txt")
}
Run $Python --version
& $Python -m maturin --version *> $null
if ($LASTEXITCODE -ne 0) { Step "Installing maturin"; Run $Python -m pip install "maturin>=1.9,<2" }
if (-not $SkipTests) {
  & $Python -m pytest --version *> $null
  if ($LASTEXITCODE -ne 0) { Run $Python -m pip install pytest }
}

New-Item -ItemType Directory -Force -Path (Join-Path $Dist "wheels") | Out-Null

# --- Python extension wheel ----------------------------------------------------------------
Step "Building the biowave_core wheel (release)"
Get-ChildItem (Join-Path $Dist "wheels") -Filter "biowave_core-*.whl" -ErrorAction SilentlyContinue | Remove-Item -Force
Push-Location $Root
try { Run $Python -m maturin build --release --interpreter $Python --out (Join-Path $Dist "wheels") } finally { Pop-Location }
$Wheel = Get-ChildItem (Join-Path $Dist "wheels") -Filter "biowave_core-*.whl" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $Wheel) { Die "no wheel was produced" }

Step "Installing the wheel into code\.venv"
Run $Python -m pip install --force-reinstall --no-deps $Wheel.FullName
Run $Python -c "import biowave_core as b; print('biowave_core', b.__version__, 'OK, 11 channels ->', b.feature_count(11), 'features')"

# --- standalone mouse controller -----------------------------------------------------------
Step "Building biowave_mouse (release)"
Push-Location (Join-Path $Root "rust_core")
try {
  Run cargo build --release -p biowave_mouse
  Copy-Item "target\release\biowave_mouse.exe" (Join-Path $Dist "biowave_mouse-windows-$Arch.exe") -Force
  if ($Onnx) {
    Step "Building biowave_mouse with ONNX Runtime (release)"
    # Separate target dir so the two variants do not rebuild each other.
    Run cargo build --release -p biowave_mouse --features onnx --target-dir target\onnx
    Copy-Item "target\onnx\release\biowave_mouse.exe" (Join-Path $Dist "biowave_mouse-onnx-windows-$Arch.exe") -Force
    # If ONNX Runtime was linked dynamically, its DLLs sit next to the .exe: ship them too.
    Get-ChildItem "target\onnx\release" -Filter "onnxruntime*.dll" -ErrorAction SilentlyContinue |
      ForEach-Object { Copy-Item $_.FullName $Dist -Force }
  }
} finally { Pop-Location }

# --- tests ---------------------------------------------------------------------------------
if (-not $SkipTests) {
  Step "Rust tests"
  Push-Location (Join-Path $Root "rust_core")
  try { Run cargo test --workspace --release } finally { Pop-Location }

  Step "Python tests (against the installed wheel)"
  Push-Location (Join-Path $Root "code")
  $env:QT_QPA_PLATFORM = "offscreen"
  try { Run $Python -m pytest -q } finally { Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue; Pop-Location }
}
if ($E2E) {
  Step "End-to-end mouse check"
  Push-Location (Join-Path $Root "code")
  try { Run $Python benchmarks\rust_mouse_e2e.py } finally { Pop-Location }
}

# --- summary -------------------------------------------------------------------------------
Step "Checksums"
$files = @(Get-ChildItem (Join-Path $Dist "wheels") -Filter "*.whl") + @(Get-ChildItem $Dist -Filter "biowave_mouse-*.exe")
$sums = $files | ForEach-Object {
  $rel = $_.FullName.Substring($Dist.Length + 1).Replace("\", "/")
  "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $rel
}
$sums | Set-Content -Encoding ascii (Join-Path $Dist "SHA256SUMS")
$sums | ForEach-Object { Write-Host $_ }

Step "Done"
Get-ChildItem $Dist -Recurse -File | Select-Object @{n = "File"; e = { $_.FullName.Substring($Dist.Length + 1) } }, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 2) } } | Format-Table -AutoSize
Write-Host "Run the mouse controller (dry run first):"
Write-Host "  dist\biowave_mouse-windows-$Arch.exe --model trained_model\<name>_model.bwmodel.json --wifi <device-ip> --dry-run"
Write-Host "Install the wheel into another environment:"
Write-Host "  <python> -m pip install $($Wheel.FullName)"
