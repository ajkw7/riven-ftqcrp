# Builds the Riven C++ and Rust native extensions and installs them into
# python/riven/, so `import riven` works against a freshly built core.
#
# Usage: pwsh scripts/build.ps1 [-Config Release|Debug] [-SkipTests]
param(
    [ValidateSet("Release", "Debug")]
    [string]$Config = "Release",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
# The extensions only work with the Python they are built for, so use the project's own.
$pyExe = (uv run --project "$root/python" python -c "import sys; print(sys.executable)")
if ($LASTEXITCODE -ne 0 -or -not $pyExe) { throw "uv could not set up the Python environment" }

Write-Host "==> Configuring C++ core ($Config)"
$cmakeArgs = @("-S", "$root/cpp", "-B", "$root/cpp/build", "-DCMAKE_BUILD_TYPE=$Config", "-DPython3_EXECUTABLE=$pyExe")
cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

Write-Host "==> Building C++ core"
cmake --build "$root/cpp/build" --config $Config --target riven_cpp riven_cpp_smoke_test
if ($LASTEXITCODE -ne 0) { throw "C++ build failed" }

if (-not $SkipTests) {
    Write-Host "==> Running C++ smoke tests"
    $smokeExe = "$root/cpp/build/$Config/riven_cpp_smoke_test.exe"
    if (-not (Test-Path $smokeExe)) { $smokeExe = "$root/cpp/build/riven_cpp_smoke_test.exe" }
    & $smokeExe
    if ($LASTEXITCODE -ne 0) { throw "C++ smoke tests failed" }
}

Write-Host "==> Copying C++ extension into python/riven"
$cppExt = Get-ChildItem "$root/cpp/build" -Recurse -Filter "riven_cpp*.pyd" | Select-Object -First 1
if (-not $cppExt) { throw "Could not find built riven_cpp*.pyd" }
Copy-Item $cppExt.FullName "$root/python/riven/" -Force

Write-Host "==> Building Rust core"
Push-Location "$root/rust"
try {
    if (-not $SkipTests) {
        cargo test --workspace
        if ($LASTEXITCODE -ne 0) { throw "Rust tests failed" }
    }
    $cargoConfig = @(if ($Config -ne "Debug") { "--release" })
    cargo build @cargoConfig -p riven-pyo3
    if ($LASTEXITCODE -ne 0) { throw "Rust build failed" }
} finally {
    Pop-Location
}

Write-Host "==> Copying Rust extension into python/riven"
$rustOutDir = if ($Config -eq "Debug") { "debug" } else { "release" }
Copy-Item "$root/rust/target/$rustOutDir/riven_rust.dll" "$root/python/riven/riven_rust.pyd" -Force

Write-Host "==> Done. Verify with: uv run --project python python -c `"import riven; print(riven.status())`""
