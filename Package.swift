// swift-tools-version: 5.9
// Zero-unsafe compiler flags SwiftPM package for Serval (iOS / macOS / tvOS / visionOS).
// Dispatches NEON_V80 -> NEON_PMULL -> NEON_SHA3 (EOR3) at runtime on Apple Silicon & iPhone,
// and portable Scalar on legacy x86_64 Simulator.

import PackageDescription

let package = Package(
    name: "Serval",
    platforms: [
        .iOS(.v15),
        .macOS(.v12),
        .tvOS(.v15),
        .visionOS(.v1),
    ],
    products: [
        .library(name: "CServal", targets: ["CServal"]),
    ],
    targets: [
        .target(
            name: "CServal",
            path: ".",
            sources: [
                "src/serval_cpuid.cpp",
                "src/internal/core/tower_tables.cpp",
                "src/internal/kernels/kernels_dispatch.cpp",
                "src/internal/kernels/kernels_scalar.cpp",
                "src/internal/v2_common/v2_primitives.cpp",
                "src/internal/v2_stream/v2_stream_scalar.cpp",
                "src/internal/v2_stream/m2_dec.cpp",
                "src/internal/v2_stream/r4_stream.cpp",
                "src/internal/v2_stream/t32_stream.cpp",
                "src/internal/v2_stream/uep_stream.cpp",
                "src/serval_c.cpp",
                "src/internal/kernels/kernels_neon.cpp",
                "src/internal/v2_stream/v2_stream_neon.cpp",
                "src/internal/kernels/arm64_pmull/kernels_neon_pmull.cpp",
                "src/internal/kernels/kernels_neon_sha3.cpp",
                "src/internal/v2_stream/v2_stream_neon_sha3.cpp",
            ],
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("src"),
                .headerSearchPath("src/internal"),
                .define("SERVAL_BUILDING", to: "1"),
                .define("SERVAL_SWIFTPM_BUILD", to: "1"),
            ]
        ),
    ],
    cxxLanguageStandard: .cxx20
)
