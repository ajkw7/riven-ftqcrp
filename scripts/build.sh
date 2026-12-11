#!/usr/bin/env bash
# Builds the Riven C++ and Rust native extensions and installs them into
# python/riven/, so `import riven` works against a freshly built core.
#
# Usage: scripts/build.sh [Release|Debug] [--skip-tests]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="Release"
SKIP_TESTS=false
for arg in "$@"; do
  case "$arg" in
    Release|Debug) CONFIG="$arg" ;;
    --skip-tests) SKIP_TESTS=true ;;
    *)
      echo "Unknown argument: $arg (expected Release|Debug|--skip-tests)" >&2
      exit 1
      ;;
  esac
done

PY_EXE="${PYTHON:-}"
if [ -z "$PY_EXE" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PY_EXE="$(python3 -c 'import sys; print(sys.executable)')"
  else
    PY_EXE="$(python -c 'import sys; print(sys.executable)')"
  fi
fi

OS="$(uname -s)"
echo "==> Configuring C++ core ($CONFIG)"
cmake -S "$ROOT/cpp" -B "$ROOT/cpp/build" -DCMAKE_BUILD_TYPE="$CONFIG" -DPython3_EXECUTABLE="$PY_EXE"

echo "==> Building C++ core"
cmake --build "$ROOT/cpp/build" --target riven_cpp riven_cpp_smoke_test

if [ "$SKIP_TESTS" != true ]; then
  echo "==> Running C++ smoke tests"
  ctest --test-dir "$ROOT/cpp/build" --output-on-failure
fi

echo "==> Copying C++ extension into python/riven"
cp "$ROOT"/cpp/build/riven_cpp*.so "$ROOT/python/riven/"

echo "==> Building Rust core"
cd "$ROOT/rust"
if [ "$SKIP_TESTS" != true ]; then
  cargo test --workspace
fi
if [ "$CONFIG" = "Debug" ]; then
  cargo build -p riven-pyo3
  RUST_OUT_DIR=debug
else
  cargo build --release -p riven-pyo3
  RUST_OUT_DIR=release
fi

echo "==> Copying Rust extension into python/riven"
if [ "$OS" = "Darwin" ]; then
  cp "$ROOT/rust/target/$RUST_OUT_DIR/libriven_rust.dylib" "$ROOT/python/riven/riven_rust.so"
else
  cp "$ROOT/rust/target/$RUST_OUT_DIR/libriven_rust.so" "$ROOT/python/riven/riven_rust.so"
fi

echo "==> Done. Verify with: $PY_EXE -c \"import sys; sys.path.insert(0,'python'); import riven; print(riven.status())\""
