#!/usr/bin/env bash
# Builds OpenBLAS, Fortran SLICOT and the Go test binary into $CMPDIR.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$CMPDIR"/{build/f,out,prob}
cd "$CMPDIR"
[ -d openblas ] || git clone -q --depth 1 -b "$OPENBLAS" https://github.com/OpenMathLib/OpenBLAS openblas
[ -d slicot ] || git clone -q https://github.com/SLICOT/SLICOT-Reference slicot
git -C slicot checkout -q "$SLICOT"
make -C openblas -j"$(nproc)" USE_OPENMP=0 NUM_THREADS=64 libs netlib shared >openblas.log 2>&1 || { tail -50 openblas.log; exit 1; }
cp -L openblas/libopenblas.so.0 build/f/
ln -sf libopenblas.so.0 build/f/libopenblas.so
mkdir -p obj
ls slicot/src/*.f | xargs -P "$(nproc)" -I{} sh -c 'gfortran -O3 -fPIC -w -c "$1" -o obj/$(basename "$1" .f).o' _ {}
gfortran -O3 -fPIC -w -c slicot/src/lapack_aux/dlacpy_slc.f -o obj/aux_dlacpy_slc.o
gfortran -shared -o build/f/libslicotf.dylib obj/*.o -Lbuild/f -lopenblas -Wl,-rpath,'$ORIGIN' -Wl,--no-undefined
gcc -O3 -fPIC -shared -DFORT -o build/f/floop.dylib "$here/c/floop.c" -Lbuild/f -l:libslicotf.dylib -lopenblas -lgfortran -Wl,-rpath,'$ORIGIN'
(cd "$here/c" && python3 gen.py && python3 gen2.py)
cp "$here"/prob/* prob/ # the saved models win over the rebuilt ones
for f in "$here"/go/*.txt; do cp "$f" "$GITHUB_WORKSPACE/$(basename "$f" .txt)"; done
(cd "$GITHUB_WORKSPACE" && go test -c -o "$CMPDIR/go.test" .)
rm "$GITHUB_WORKSPACE"/zz_{cmp,work}_test.go
