#!/usr/bin/env bash
# Builds mofumofu on Linux.
#
#   ./build-linux.sh                 HIP build (RDNA 4) in build-hip/, executables in bin/
#   ./build-linux.sh --cpu           CPU-only build in build-cpu/, executables in build-cpu/bin/
#   ./build-linux.sh --rocm /opt/rocm --test
#
# The CPU build writes its executables to build-cpu/bin so that it never overwrites the
# HIP build's mofu-inspect and test executables in bin/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE=hip
ROCM_ARG=""
RUN_TESTS=0
CLEAN=0
JOBS="$(nproc 2>/dev/null || echo 4)"
BUILD_TYPE=Release

usage() {
    cat <<'EOF'
Usage: ./build-linux.sh [--hip | --cpu] [--rocm PATH] [--test] [--clean] [--jobs N]

  --hip         HIP build for RDNA 4 (gfx1200 / gfx1201) in build-hip/ (default).
                Outputs bin/mofu, bin/mofu-calibrate, bin/mofu-inspect and tests.
  --cpu         CPU-only build in build-cpu/ (mofu-inspect and CPU unit tests, no ROCm).
                Outputs go to build-cpu/bin/ so the HIP binaries in bin/ stay intact.
  --rocm PATH   ROCm root. Otherwise: $ROCM_PATH, then `rocm-sdk path --root`
                (an activated venv with the ROCm SDK wheels), then /opt/rocm.
  --test        Run ctest after building. With --hip this includes GPU tests.
  --clean       Delete the build directory of the selected mode first.
  --jobs N      Parallel build jobs (default: nproc).
  -h, --help    Show this help.
EOF
}

die() { echo "error: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hip) MODE=hip ;;
        --cpu) MODE=cpu ;;
        --rocm)
            [[ $# -ge 2 && -n "$2" ]] || die "--rocm expects a path"
            ROCM_ARG="$2"; shift ;;
        --rocm=*) ROCM_ARG="${1#--rocm=}"; [[ -n "$ROCM_ARG" ]] || die "--rocm expects a path" ;;
        --test) RUN_TESTS=1 ;;
        --clean) CLEAN=1 ;;
        --jobs|-j)
            [[ $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]] || die "--jobs expects a positive number"
            JOBS="$2"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option: $1" ;;
    esac
    shift
done

[[ "$(uname -s)" == Linux ]] || die "this script is for Linux; see README.md for the Windows build"
command -v cmake >/dev/null || die "cmake not found (sudo apt install cmake)"
command -v ninja >/dev/null || die "ninja not found (sudo apt install ninja-build)"

# Finds clang++ under a ROCm root (TheRock / rocm-sdk wheels use lib/llvm, older packages llvm/).
rocm_clang() {
    local root="$1" candidate
    for candidate in "$root/lib/llvm/bin/clang++" "$root/llvm/bin/clang++"; do
        if [[ -x "$candidate" ]]; then echo "$candidate"; return 0; fi
    done
    return 1
}

# A usable root has both ROCm clang++ and hip-config.cmake.
rocm_ok() {
    local root="$1"
    [[ -n "$root" && -d "$root" ]] || return 1
    rocm_clang "$root" >/dev/null || return 1
    [[ -f "$root/lib/cmake/hip/hip-config.cmake" ]] || return 1
}

find_rocm() {
    local candidate
    if [[ -n "$ROCM_ARG" ]]; then
        rocm_ok "$ROCM_ARG" || die "--rocm $ROCM_ARG: needs lib/llvm/bin/clang++ (or llvm/bin/clang++) and lib/cmake/hip/hip-config.cmake"
        echo "$ROCM_ARG"; return
    fi
    if [[ -n "${ROCM_PATH:-}" ]]; then
        if rocm_ok "$ROCM_PATH"; then echo "$ROCM_PATH"; return; fi
        echo "warning: ROCM_PATH=$ROCM_PATH lacks clang++ or hip-config.cmake; trying other locations" >&2
    fi
    if command -v rocm-sdk >/dev/null 2>&1; then
        candidate="$(rocm-sdk path --root 2>/dev/null || true)"
        if rocm_ok "$candidate"; then echo "$candidate"; return; fi
    fi
    if rocm_ok /opt/rocm; then echo /opt/rocm; return; fi
    die "ROCm not found. Pass --rocm PATH, set ROCM_PATH, activate a venv with the ROCm SDK (rocm-sdk), or install ROCm in /opt/rocm. Use --cpu for a CPU-only build."
}

# CMake keeps the compiler of an existing build tree; a different one needs a fresh directory.
check_cached_compiler() {
    local build="$1" wanted="$2" cached
    [[ -f "$build/CMakeCache.txt" ]] || return 0
    cached="$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "$build/CMakeCache.txt" | head -n1)"
    if [[ -n "$cached" && -n "$wanted" && "$(readlink -f "$cached")" != "$(readlink -f "$wanted")" ]]; then
        die "$build was configured with $cached; rerun with --clean to switch to $wanted"
    fi
}

if [[ "$MODE" == hip ]]; then
    BUILD="$ROOT/build-hip"
    BIN="$ROOT/bin"
    ROCM="$(find_rocm)"
    ROCM="$(cd "$ROCM" && pwd)"
    CXX_PATH="$(rocm_clang "$ROCM")"
    echo "ROCm root : $ROCM"
    echo "Compiler  : $CXX_PATH"
else
    BUILD="$ROOT/build-cpu"
    BIN="$BUILD/bin"
    CXX_PATH=""
    [[ -z "$ROCM_ARG" ]] || echo "note: --rocm is ignored for --cpu" >&2
fi
echo "Build dir : $BUILD"
echo "Output dir: $BIN"

if [[ "$CLEAN" -eq 1 && -d "$BUILD" ]]; then
    echo "Removing $BUILD"
    rm -rf -- "$BUILD"
fi

configure=(cmake -S "$ROOT" -B "$BUILD" -G Ninja
    "-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
    "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$BIN")
if [[ "$MODE" == hip ]]; then
    check_cached_compiler "$BUILD" "$CXX_PATH"
    configure+=(-DRDNA4_HIP=ON
        "-DCMAKE_CXX_COMPILER=$CXX_PATH"
        "-DCMAKE_PREFIX_PATH=$ROCM"
        "-DRDNA4_ROCM_ROOT=$ROCM")
else
    configure+=(-DRDNA4_HIP=OFF)
fi

"${configure[@]}"
cmake --build "$BUILD" --parallel "$JOBS"

if [[ "$RUN_TESTS" -eq 1 ]]; then
    [[ "$MODE" == cpu ]] || echo "note: running the HIP test suite, including GPU tests"
    ctest --test-dir "$BUILD" --output-on-failure
fi

echo
if [[ "$MODE" == hip ]]; then
    echo "Done. Try: $BIN/mofu doctor"
else
    echo "Done. Try: $BIN/mofu-inspect hardware"
fi
