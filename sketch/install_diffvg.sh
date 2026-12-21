#!/bin/bash
# Build pydiffvg (https://github.com/BachiLi/diffvg) with CUDA and install it into the active Python
# environment. Needs nvcc (CUDA 12) on the PATH, cmake < 3.27 and ninja (sketch/requirements.txt).
# DIFFVG_ARCHS lists the GPU compute capabilities to build for.
set -e
SRC=${1:-diffvg}
ARCHS=${DIFFVG_ARCHS:-"80 86 89 90 120"}
[ -d "$SRC" ] || git clone --recursive https://github.com/BachiLi/diffvg.git "$SRC"
cd "$SRC"
sed -i 's/-std=c++11/-std=c++17/; s/CMAKE_CUDA_STANDARD 11/CMAKE_CUDA_STANDARD 17/; s/CXX_STANDARD 11/CXX_STANDARD 17/' CMakeLists.txt
GENCODE=""
for a in $ARCHS; do GENCODE="$GENCODE -gencode arch=compute_$a,code=sm_$a"; done
INC=$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])")
LIB=$(python -c "import sysconfig, os; print(os.path.join(sysconfig.get_config_var('LIBDIR'), sysconfig.get_config_var('LDLIBRARY')))")
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DDIFFVG_CUDA=1 -DCUDA_NVCC_FLAGS="$GENCODE" \
  -DPython_EXECUTABLE="$(which python)" -DPython_INCLUDE_DIR="$INC" -DPython_LIBRARY="$LIB" \
  -DPYTHON_EXECUTABLE="$(which python)" -DPYTHON_INCLUDE_PATH="$INC" -DPYTHON_INCLUDE_DIR="$INC" -DPYTHON_LIBRARY="$LIB" \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$PWD/build/lib"
ninja -C build
cp build/lib/diffvg*.so "$SITE"/
rm -rf "$SITE/pydiffvg" && cp -r pydiffvg "$SITE"/pydiffvg
python -c "import torch, pydiffvg; print('pydiffvg installed')"
