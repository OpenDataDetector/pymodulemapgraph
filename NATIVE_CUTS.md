# Build against a native-cut ModuleMapGraph checkout

The local source override makes the MMG checkout explicit:

```bash
python -m pip install . --no-build-isolation \
  -C cmake.define.MMG_SOURCE_DIR=/absolute/path/to/ModuleMapGraph \
  -C cmake.define.CMAKE_CUDA_ARCHITECTURES=native
```

The build environment needs scikit-build-core, setuptools-scm, NumPy, CMake,
Ninja, CUDA, ROOT and Boost. Use the compiler/Python/ROOT environment matching
Acorn. Without `MMG_SOURCE_DIR`, the existing pinned MMG release is used.

`pymmg.supported_triplet_cuts` reports the additional cuts available in the
compiled backend. It is empty for an older MMG backend. Acorn checks this
capability before using a map containing these bounds.

The four additional cuts run within MMG's existing triplet kernel. The map's
new min/max branches are sufficient; statistics counts are not required.
Native MMG propagates its CUDA arithmetic options to the wrapper, which
instantiates MMG templates directly.

For profiling, add `-C cmake.define.MMG_ENABLE_TRIPLET_BENCHMARK=ON`.
This exposes `last_triplet_kernel_ms()` and `last_triplet_stage_ms()` on the
wrapped builder and enables MMG's benchmark modes. Use a normal build for
production inference.
