# Serval’s C API from Rust

Use `purrfec-serval-sys` when you need the 21 functions of the `SERVAL_1.0` ABI or want to manage native storage directly. For owned handles and checked slices, use [purrfec-serval](../README.md).

## Who owns the memory?

1. Match the [Rust declarations](src/lib.rs) to [serval.h](../../../include/serval/serval.h). Zero-initialized stream parameters resolve to a 128-packet window and a maximum payload of 1,408 bytes.
2. Call `serval_plan`. Check the status before reading any lengths. Allocate a separate block for each handle with `SERVAL_ALIGNMENT_BYTES` alignment. A plain `Vec<u8>` has no 64-byte alignment guarantee.
3. Keep each workspace live and stable. Pass valid nonoverlapping output buffers and copy borrowed callback payloads before returning. Never unwind through a C callback.
4. Call the matching destroy function before releasing the block. Destroy invalidates the handle and leaves the allocation with you.

The [wire reference](../../../code_math.md) gives struct offsets. The [receive loop](../../../docs/USAGE.md#when-should-i-retry) explains status signs, batch progress and the General replay exception.

## Where does Cargo find the C++ files?

[build.rs](build.rs) uses `cc` and [native_sources.manifest](../../../cmake/native_sources.manifest) to compile the C++20 sources without CMake. An explicit `SERVAL_SRC_DIR` takes precedence. Otherwise the build looks for bundled `_csrc` and, in a development checkout, the repository root.

For a source package, [stage_csrc.sh](../stage_csrc.sh) refreshes the bundled headers, sources, manifest and license files. Run it from a checkout before packaging. A normal repository build can use the sources in place.
