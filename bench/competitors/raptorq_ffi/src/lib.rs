#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_char;
use std::slice;

use raptorq::{
    EncodingPacket, ObjectTransmissionInformation, PayloadId, SourceBlockDecoder,
    SourceBlockEncoder, SourceBlockEncodingPlan,
};

pub const RAPTORQ_FFI_OK: i32 = 0;
pub const RAPTORQ_FFI_NEED_MORE: i32 = 1;
pub const RAPTORQ_FFI_INVALID_INPUT: i32 = -1;
pub const RAPTORQ_FFI_UNSUPPORTED_K: i32 = -2;
pub const RAPTORQ_FFI_UNSUPPORTED_ESI: i32 = -3;

const MAX_K: u32 = 56403;
const MAX_ESI: u32 = (1u32 << 24) - 1; // RFC 6330 24-bit ESI

pub struct RaptorqPlan {
    inner: SourceBlockEncodingPlan,
    k: u16,
}

pub struct RaptorqEncoder {
    inner: SourceBlockEncoder,
    k: u16,
    symbol_size: u16,
}

#[inline]
fn make_oti(k: u16, symbol_size: u16) -> ObjectTransmissionInformation {
    let alignment: u8 = if symbol_size >= 8 && symbol_size % 8 == 0 {
        8
    } else {
        1
    };
    let transfer_length = (k as u64) * (symbol_size as u64);
    ObjectTransmissionInformation::new(transfer_length, symbol_size, 1, 1, alignment)
}

#[inline]
fn emit_repairs_coalesced(
    enc: &SourceBlockEncoder,
    k: u32,
    symbol_size: usize,
    repair_esis: &[u32],
    repairs_out: &mut [u8],
) -> i32 {
    let n = repair_esis.len();
    if n == 0 {
        return RAPTORQ_FFI_OK;
    }
    for &esi in repair_esis {
        if esi < k || esi > MAX_ESI {
            return RAPTORQ_FFI_UNSUPPORTED_ESI;
        }
    }

    let mut i = 0usize;
    while i < n {
        let start_esi = repair_esis[i];
        let mut run_len = 1usize;
        while i + run_len < n && repair_esis[i + run_len] == start_esi + (run_len as u32) {
            run_len += 1;
        }
        let start_repair_id = start_esi - k;
        let packets = enc.repair_packets(start_repair_id, run_len as u32);
        for (j, pkt) in packets.into_iter().enumerate() {
            let dst_off = (i + j) * symbol_size;
            repairs_out[dst_off..dst_off + symbol_size].copy_from_slice(pkt.data());
        }
        i += run_len;
    }

    RAPTORQ_FFI_OK
}

#[no_mangle]
pub extern "C" fn raptorq_ffi_isa_name() -> *const c_char {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            if std::is_x86_feature_detected!("gfni") {
                return b"avx512_gfni\0".as_ptr() as *const c_char;
            }
            return b"avx512\0".as_ptr() as *const c_char;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi1") {
            return b"avx2\0".as_ptr() as *const c_char;
        }
        if std::is_x86_feature_detected!("ssse3") {
            return b"ssse3\0".as_ptr() as *const c_char;
        }
        return b"scalar\0".as_ptr() as *const c_char;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return b"neon\0".as_ptr() as *const c_char;
        }
        return b"scalar\0".as_ptr() as *const c_char;
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        b"scalar\0".as_ptr() as *const c_char
    }
}

#[no_mangle]
pub extern "C" fn raptorq_ffi_max_k() -> u32 {
    MAX_K
}

#[no_mangle]
pub extern "C" fn raptorq_ffi_max_esi() -> u32 {
    MAX_ESI
}

#[no_mangle]
pub extern "C" fn raptorq_ffi_plan_generate(k: u16) -> *mut RaptorqPlan {
    if k == 0 || (k as u32) > MAX_K {
        return std::ptr::null_mut();
    }
    let inner = SourceBlockEncodingPlan::generate(k);
    Box::into_raw(Box::new(RaptorqPlan { inner, k }))
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_ffi_plan_free(plan: *mut RaptorqPlan) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_ffi_encode_with_plan(
    plan: *const RaptorqPlan,
    k: u16,
    symbol_size: u16,
    src_data: *const u8,
    repair_esis: *const u32,
    num_repairs: usize,
    repairs_out: *mut u8,
) -> i32 {
    if plan.is_null() || src_data.is_null() || k == 0 || symbol_size == 0 {
        return RAPTORQ_FFI_INVALID_INPUT;
    }
    if (k as u32) > MAX_K {
        return RAPTORQ_FFI_UNSUPPORTED_K;
    }
    let plan_ref = unsafe { &*plan };
    if plan_ref.k != k {
        return RAPTORQ_FFI_INVALID_INPUT;
    }
    if num_repairs > 0 && (repair_esis.is_null() || repairs_out.is_null()) {
        return RAPTORQ_FFI_INVALID_INPUT;
    }

    let ss = symbol_size as usize;
    let total_bytes = (k as usize) * ss;
    let src_slice = unsafe { slice::from_raw_parts(src_data, total_bytes) };
    let oti = make_oti(k, symbol_size);

    let enc = SourceBlockEncoder::with_encoding_plan(0, &oti, src_slice, &plan_ref.inner);

    if num_repairs == 0 {
        return RAPTORQ_FFI_OK;
    }
    let esis = unsafe { slice::from_raw_parts(repair_esis, num_repairs) };
    let out_slice = unsafe { slice::from_raw_parts_mut(repairs_out, num_repairs * ss) };
    emit_repairs_coalesced(&enc, k as u32, ss, esis, out_slice)
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_ffi_encoder_create(
    plan: *const RaptorqPlan,
    k: u16,
    symbol_size: u16,
    src_data: *const u8,
) -> *mut RaptorqEncoder {
    if plan.is_null() || src_data.is_null() || k == 0 || symbol_size == 0 || (k as u32) > MAX_K {
        return std::ptr::null_mut();
    }
    let plan_ref = unsafe { &*plan };
    if plan_ref.k != k {
        return std::ptr::null_mut();
    }
    let ss = symbol_size as usize;
    let total_bytes = (k as usize) * ss;
    let src_slice = unsafe { slice::from_raw_parts(src_data, total_bytes) };
    let oti = make_oti(k, symbol_size);
    let inner = SourceBlockEncoder::with_encoding_plan(0, &oti, src_slice, &plan_ref.inner);
    Box::into_raw(Box::new(RaptorqEncoder {
        inner,
        k,
        symbol_size,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_ffi_encoder_repair_batch(
    enc: *const RaptorqEncoder,
    repair_esis: *const u32,
    num_repairs: usize,
    repairs_out: *mut u8,
) -> i32 {
    if enc.is_null() {
        return RAPTORQ_FFI_INVALID_INPUT;
    }
    if num_repairs == 0 {
        return RAPTORQ_FFI_OK;
    }
    if repair_esis.is_null() || repairs_out.is_null() {
        return RAPTORQ_FFI_INVALID_INPUT;
    }
    let enc_ref = unsafe { &*enc };
    let ss = enc_ref.symbol_size as usize;
    let esis = unsafe { slice::from_raw_parts(repair_esis, num_repairs) };
    let out_slice = unsafe { slice::from_raw_parts_mut(repairs_out, num_repairs * ss) };
    emit_repairs_coalesced(&enc_ref.inner, enc_ref.k as u32, ss, esis, out_slice)
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_ffi_encoder_free(enc: *mut RaptorqEncoder) {
    if !enc.is_null() {
        drop(unsafe { Box::from_raw(enc) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_ffi_decode_batch(
    k: u16,
    symbol_size: u16,
    esis: *const u32,
    flat_payloads: *const u8,
    num_packets: usize,
    out_data: *mut u8,
    out_len: usize,
) -> i32 {
    if k == 0
        || symbol_size == 0
        || esis.is_null()
        || flat_payloads.is_null()
        || out_data.is_null()
    {
        return RAPTORQ_FFI_INVALID_INPUT;
    }
    if (k as u32) > MAX_K {
        return RAPTORQ_FFI_UNSUPPORTED_K;
    }
    let ss = symbol_size as usize;
    let block_bytes = (k as usize) * ss;
    if out_len < block_bytes || num_packets < (k as usize) {
        return RAPTORQ_FFI_INVALID_INPUT;
    }

    let esi_slice = unsafe { slice::from_raw_parts(esis, num_packets) };
    for &esi in esi_slice {
        if esi > MAX_ESI {
            return RAPTORQ_FFI_UNSUPPORTED_ESI;
        }
    }
    let payload_slice = unsafe { slice::from_raw_parts(flat_payloads, num_packets * ss) };

    let oti = make_oti(k, symbol_size);
    let mut decoder = SourceBlockDecoder::new(0, &oti, block_bytes as u64);

    let packets = (0..num_packets).map(|i| {
        let off = i * ss;
        EncodingPacket::new(
            PayloadId::new(0, esi_slice[i]),
            payload_slice[off..off + ss].to_vec(),
        )
    });

    match decoder.decode(packets) {
        Some(recovered) => {
            if recovered.len() < block_bytes {
                return RAPTORQ_FFI_INVALID_INPUT;
            }
            let out_slice = unsafe { slice::from_raw_parts_mut(out_data, block_bytes) };
            out_slice.copy_from_slice(&recovered[..block_bytes]);
            RAPTORQ_FFI_OK
        }
        None => RAPTORQ_FFI_NEED_MORE,
    }
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_ffi_decode_incremental(
    k: u16,
    symbol_size: u16,
    esis: *const u32,
    flat_payloads: *const u8,
    total_packets: usize,
    out_data: *mut u8,
    out_len: usize,
    packets_used_out: *mut usize,
) -> i32 {
    if !packets_used_out.is_null() {
        unsafe { *packets_used_out = 0 };
    }
    if k == 0
        || symbol_size == 0
        || esis.is_null()
        || flat_payloads.is_null()
        || out_data.is_null()
    {
        return RAPTORQ_FFI_INVALID_INPUT;
    }
    if (k as u32) > MAX_K {
        return RAPTORQ_FFI_UNSUPPORTED_K;
    }
    let k_usize = k as usize;
    let ss = symbol_size as usize;
    let block_bytes = k_usize * ss;
    if out_len < block_bytes || total_packets < k_usize {
        return RAPTORQ_FFI_INVALID_INPUT;
    }

    let esi_slice = unsafe { slice::from_raw_parts(esis, total_packets) };
    for &esi in esi_slice {
        if esi > MAX_ESI {
            return RAPTORQ_FFI_UNSUPPORTED_ESI;
        }
    }
    let payload_slice = unsafe { slice::from_raw_parts(flat_payloads, total_packets * ss) };

    let oti = make_oti(k, symbol_size);
    let mut decoder = SourceBlockDecoder::new(0, &oti, block_bytes as u64);

    // Feed initial K packets as a batch (zero decode attempts before K)
    let first_k = (0..k_usize).map(|i| {
        let off = i * ss;
        EncodingPacket::new(
            PayloadId::new(0, esi_slice[i]),
            payload_slice[off..off + ss].to_vec(),
        )
    });

    if let Some(recovered) = decoder.decode(first_k) {
        if recovered.len() < block_bytes {
            return RAPTORQ_FFI_INVALID_INPUT;
        }
        let out_slice = unsafe { slice::from_raw_parts_mut(out_data, block_bytes) };
        out_slice.copy_from_slice(&recovered[..block_bytes]);
        if !packets_used_out.is_null() {
            unsafe { *packets_used_out = k_usize };
        }
        return RAPTORQ_FFI_OK;
    }

    // Feed overhead packets one at a time until solved
    for i in k_usize..total_packets {
        let off = i * ss;
        let pkt = EncodingPacket::new(
            PayloadId::new(0, esi_slice[i]),
            payload_slice[off..off + ss].to_vec(),
        );
        if let Some(recovered) = decoder.decode(std::iter::once(pkt)) {
            if recovered.len() < block_bytes {
                return RAPTORQ_FFI_INVALID_INPUT;
            }
            let out_slice = unsafe { slice::from_raw_parts_mut(out_data, block_bytes) };
            out_slice.copy_from_slice(&recovered[..block_bytes]);
            if !packets_used_out.is_null() {
                unsafe { *packets_used_out = i + 1 };
            }
            return RAPTORQ_FFI_OK;
        }
    }

    if !packets_used_out.is_null() {
        unsafe { *packets_used_out = total_packets };
    }
    RAPTORQ_FFI_NEED_MORE
}
