use purrfec_serval::{DecoderLimits, ErrorKind, Isa, StreamParams};

#[test]
fn header_enum_status_and_export_parity() {
    let hdr_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../include/serval/serval.h");
    let hdr = std::fs::read_to_string(&hdr_path).expect("failed to read include/serval/serval.h");

    let parse_const = |name: &str| -> i64 {
        for line in hdr.lines() {
            let trimmed = line.split("//").next().unwrap_or("").trim();
            if let Some(rest) = trimmed.strip_prefix(name) {
                let rest = rest.trim_start();
                if let Some(eq_rhs) = rest.strip_prefix('=') {
                    let num_str = eq_rhs
                        .split(|c: char| c == ',' || c == '}' || c.is_whitespace())
                        .find(|s| !s.is_empty())
                        .expect("missing enum value");
                    if let Some(hex) = num_str.strip_prefix("0x").or_else(|| num_str.strip_prefix("0X")) {
                        let clean = hex.trim_end_matches(['u', 'U']);
                        return i64::from_str_radix(clean, 16).expect("bad hex");
                    }
                    let clean = num_str.trim_end_matches(['u', 'U']);
                    return clean.parse::<i64>().expect("bad int");
                }
            }
        }
        panic!("constant {name} not found in serval.h");
    };

    assert_eq!(purrfec_serval_sys::SERVAL_OK as i64, parse_const("SERVAL_OK"));
    assert_eq!(purrfec_serval_sys::SERVAL_DEFERRED as i64, parse_const("SERVAL_DEFERRED"));
    assert_eq!(purrfec_serval_sys::SERVAL_DUPLICATE as i64, parse_const("SERVAL_DUPLICATE"));
    assert_eq!(purrfec_serval_sys::SERVAL_DEPENDENT as i64, parse_const("SERVAL_DEPENDENT"));
    assert_eq!(purrfec_serval_sys::SERVAL_EXPIRED as i64, parse_const("SERVAL_EXPIRED"));
    assert_eq!(purrfec_serval_sys::SERVAL_INVALID as i64, parse_const("SERVAL_INVALID"));
    assert_eq!(purrfec_serval_sys::SERVAL_SIZE as i64, parse_const("SERVAL_SIZE"));
    assert_eq!(purrfec_serval_sys::SERVAL_ALIGNMENT as i64, parse_const("SERVAL_ALIGNMENT"));
    assert_eq!(purrfec_serval_sys::SERVAL_CAPACITY as i64, parse_const("SERVAL_CAPACITY"));
    assert_eq!(purrfec_serval_sys::SERVAL_INCONSISTENT as i64, parse_const("SERVAL_INCONSISTENT"));
    assert_eq!(purrfec_serval_sys::SERVAL_UNSUPPORTED as i64, parse_const("SERVAL_UNSUPPORTED"));
    assert_eq!(purrfec_serval_sys::SERVAL_EXHAUSTED as i64, parse_const("SERVAL_EXHAUSTED"));
    assert_eq!(purrfec_serval_sys::SERVAL_NO_MEMORY as i64, parse_const("SERVAL_NO_MEMORY"));
    assert_eq!(purrfec_serval_sys::SERVAL_EMPTY as i64, parse_const("SERVAL_EMPTY"));
    assert_eq!(purrfec_serval_sys::SERVAL_DRAIN as i64, parse_const("SERVAL_DRAIN"));

    assert_eq!(purrfec_serval_sys::SERVAL_AUTO as i64, parse_const("SERVAL_AUTO"));
    assert_eq!(purrfec_serval_sys::SERVAL_SCALAR as i64, parse_const("SERVAL_SCALAR"));
    assert_eq!(purrfec_serval_sys::SERVAL_NEON as i64, parse_const("SERVAL_NEON"));
    assert_eq!(purrfec_serval_sys::SERVAL_SSSE3 as i64, parse_const("SERVAL_SSSE3"));
    assert_eq!(purrfec_serval_sys::SERVAL_AVX128 as i64, parse_const("SERVAL_AVX128"));
    assert_eq!(purrfec_serval_sys::SERVAL_AVX2 as i64, parse_const("SERVAL_AVX2"));
    assert_eq!(purrfec_serval_sys::SERVAL_AVX2_GFNI as i64, parse_const("SERVAL_AVX2_GFNI"));
    assert_eq!(purrfec_serval_sys::SERVAL_AVX512 as i64, parse_const("SERVAL_AVX512"));
    assert_eq!(purrfec_serval_sys::SERVAL_AVX512_GFNI as i64, parse_const("SERVAL_AVX512_GFNI"));
    assert_eq!(purrfec_serval_sys::SERVAL_WASM_SIMD128 as i64, parse_const("SERVAL_WASM_SIMD128"));
    assert_eq!(Isa::try_from_raw(purrfec_serval_sys::SERVAL_WASM_SIMD128).unwrap(), Isa::WasmSimd128);
    assert!(!purrfec_serval::isa_supported(Isa::WasmSimd128));
    let lim = DecoderLimits {
        isa: Some(Isa::WasmSimd128),
        ..Default::default()
    };
    assert_eq!(StreamParams::default().plan_with_limits(&lim).unwrap_err().kind(), ErrorKind::Unsupported);

    assert_eq!(purrfec_serval_sys::SERVAL_MODE_AUTO as i64, parse_const("SERVAL_MODE_AUTO"));
    assert_eq!(purrfec_serval_sys::SERVAL_MODE_GENERAL as i64, parse_const("SERVAL_MODE_GENERAL"));
    assert_eq!(purrfec_serval_sys::SERVAL_MODE_TINY as i64, parse_const("SERVAL_MODE_TINY"));
    assert_eq!(purrfec_serval_sys::SERVAL_MODE_PRIORITY as i64, parse_const("SERVAL_MODE_PRIORITY"));
    assert_eq!(purrfec_serval_sys::SERVAL_MODE_PRIORITY_8 as i64, parse_const("SERVAL_MODE_PRIORITY_8"));
    assert_eq!(purrfec_serval_sys::SERVAL_MODE_PRIORITY_16 as i64, parse_const("SERVAL_MODE_PRIORITY_16"));
    assert_eq!(purrfec_serval_sys::SERVAL_VARLEN as i64, parse_const("SERVAL_VARLEN"));
    assert_eq!(purrfec_serval_sys::SERVAL_FIXED_SIZE as i64, parse_const("SERVAL_FIXED_SIZE"));
    assert_eq!(purrfec_serval_sys::SERVAL_HIGH as i64, parse_const("SERVAL_HIGH"));
    assert_eq!(purrfec_serval_sys::SERVAL_MED as i64, parse_const("SERVAL_MED"));
    assert_eq!(purrfec_serval_sys::SERVAL_LOW as i64, parse_const("SERVAL_LOW"));
    assert_eq!(purrfec_serval_sys::SERVAL_NORMAL as i64, parse_const("SERVAL_NORMAL"));
    assert_eq!(purrfec_serval_sys::SERVAL_HIGH_ONLY as i64, parse_const("SERVAL_HIGH_ONLY"));
    assert_eq!(purrfec_serval_sys::SERVAL_HIGH_MED as i64, parse_const("SERVAL_HIGH_MED"));
    assert_eq!(purrfec_serval_sys::SERVAL_ALL as i64, parse_const("SERVAL_ALL"));
    assert_eq!(purrfec_serval_sys::SERVAL_TAIL as i64, parse_const("SERVAL_TAIL"));
}
