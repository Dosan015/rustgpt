#!/usr/bin/env bash
# Re-creates the cuda-oxide experiment environment on a fresh Ubuntu 24.04 GPU machine
# (checked on 2026-12-15: 1 x L40S, driver 620.70.06 / CUDA UMD 13.5).
# Steps come from the cuda-oxide README and book (getting-started/installation.md).
# The NVIDIA driver is NOT touched: only toolkit packages (compiler, headers, libraries).
#
#   bash exp/cuda-oxide/setup-oxide.sh            # install + build + run vecadd
#
# Afterwards: export PATH=/usr/local/cuda/bin:$PATH
set -euo pipefail

OXIDE_REV=6450374d9b346a46c0de11f283ebd4d8db036622   # NVIDIA/cuda-rust (= NVlabs/cuda-oxide)
OXIDE_DIR=${OXIDE_DIR:-$HOME/oxide}
CUDA_VER=13-5                                        # match the driver's CUDA UMD version (nvidia-smi)

# 1. CUDA apt repository. cuda-keyring may be installed while its list file is missing.
if ! apt-cache policy "cuda-nvcc-$CUDA_VER" | grep -q Candidate: || apt-cache policy "cuda-nvcc-$CUDA_VER" | grep -q 'Candidate: (none)'; then
  echo "deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ /" \
    | sudo tee /etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list
  sudo apt-get update -qq
fi

# 2. CUDA toolkit pieces (book: nvcc, cuda.h, curand.h; cuBLAS only for the reference benchmark).
#    cuda-driver-dev holds cuda.h and the link stub, not the driver.
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  "cuda-nvcc-$CUDA_VER" "cuda-driver-dev-$CUDA_VER" "cuda-cudart-dev-$CUDA_VER" "cuda-nvrtc-$CUDA_VER" "cuda-nvrtc-dev-$CUDA_VER" \
  "libcurand-dev-$CUDA_VER" "libcublas-dev-$CUDA_VER" "libnvjitlink-dev-$CUDA_VER"
CUDA_LIB=/usr/local/cuda-${CUDA_VER/-/.}/targets/x86_64-linux/lib
echo "$CUDA_LIB" | sudo tee /etc/ld.so.conf.d/cuda-${CUDA_VER}-libs.conf >/dev/null
sudo ldconfig
export PATH=/usr/local/cuda/bin:$PATH
nvcc --version | tail -1

# 3. LLVM / Clang 21 (book: clang-21 + libclang dev headers for bindgen; llc with NVPTX).
if ! command -v clang-21 >/dev/null; then
  mkdir -p "$OXIDE_DIR" && cd "$OXIDE_DIR"
  wget -q https://apt.llvm.org/llvm.sh && chmod +x llvm.sh && sudo ./llvm.sh 21
fi
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libclang-21-dev libclang-cpp21-dev libclang-common-21-dev
sudo update-alternatives --install /usr/bin/clang   clang   /usr/bin/clang-21   100
sudo update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-21 100

# 4. Pinned Rust toolchain (cuda-oxide/rust-toolchain.toml).
rustup toolchain install 1.99.1 --profile minimal -c rust-src -c rustc-dev -c llvm-tools -c clippy -c rustfmt

# 5. cuda-oxide at a fixed commit, cargo-oxide from it, doctor + official vecadd example.
mkdir -p "$OXIDE_DIR" && cd "$OXIDE_DIR"
[ -d cuda-oxide ] || git clone https://github.com/NVlabs/cuda-oxide.git
cd cuda-oxide && git checkout -q "$OXIDE_REV"
cargo +1.99.1 install --locked --path cuda-oxide/crates/cargo-oxide
cd cuda-oxide
cargo oxide doctor
cargo oxide run vecadd    # expect: ✓ SUCCESS: All 1024 elements correct!
