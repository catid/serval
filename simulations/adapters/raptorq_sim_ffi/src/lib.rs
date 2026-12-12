#![deny(unsafe_op_in_unsafe_fn)]

use std::slice;

use raptorq::{
    EncodingPacket, ObjectTransmissionInformation, PayloadId, SourceBlockDecoder,
    SourceBlockEncoder, SourceBlockEncodingPlan,
};

pub const RAPTORQ_SIM_OK: i32 = 0;
pub const RAPTORQ_SIM_NEED_MORE: i32 = 1;
pub const RAPTORQ_SIM_INVALID_INPUT: i32 = -1;
pub const RAPTORQ_SIM_UNSUPPORTED_K: i32 = -2;
pub const RAPTORQ_SIM_UNSUPPORTED_ESI: i32 = -3;

const MAX_K: u32 = 56_403;
const MAX_ESI: u32 = (1u32 << 24) - 1;
const MAX_SBN: u8 = 255;
const MAX_SLICE_BYTES: usize = isize::MAX as usize;

#[inline]
fn checked_block_len(k: u16, symbol_size: u16) -> Option<usize> {
    let total = (k as usize).checked_mul(symbol_size as usize)?;
    if total == 0 || total > MAX_SLICE_BYTES {
        return None;
    }
    Some(total)
}

pub struct RaptorqSimPlan {
    inner: SourceBlockEncodingPlan,
    k: u16,
}

pub struct RaptorqSimEncoder {
    inner: SourceBlockEncoder,
    k: u16,
    symbol_size: u16,
}

pub struct RaptorqSimDecoder {
    inner: SourceBlockDecoder,
    sbn: u8,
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

#[no_mangle]
pub extern "C" fn raptorq_sim_max_k() -> u32 {
    MAX_K
}

#[no_mangle]
pub extern "C" fn raptorq_sim_max_esi() -> u32 {
    MAX_ESI
}

#[no_mangle]
pub extern "C" fn raptorq_sim_max_sbn() -> u8 {
    MAX_SBN
}

#[no_mangle]
pub extern "C" fn raptorq_sim_plan_generate(k: u16) -> *mut RaptorqSimPlan {
    if k == 0 || (k as u32) > MAX_K {
        return std::ptr::null_mut();
    }
    let inner = SourceBlockEncodingPlan::generate(k);
    Box::into_raw(Box::new(RaptorqSimPlan { inner, k }))
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_sim_plan_free(plan: *mut RaptorqSimPlan) {
    if !plan.is_null() {
        drop(unsafe { Box::from_raw(plan) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_sim_encoder_create(
    plan: *const RaptorqSimPlan,
    sbn: u8,
    k: u16,
    symbol_size: u16,
    src_data: *const u8,
    src_len: usize,
) -> *mut RaptorqSimEncoder {
    if plan.is_null() || src_data.is_null() || k == 0 || symbol_size == 0 || (k as u32) > MAX_K {
        return std::ptr::null_mut();
    }
    let plan_ref = unsafe { &*plan };
    if plan_ref.k != k {
        return std::ptr::null_mut();
    }
    let expected = match checked_block_len(k, symbol_size) {
        Some(n) => n,
        None => return std::ptr::null_mut(),
    };
    if src_len != expected {
        return std::ptr::null_mut();
    }
    let src_slice = unsafe { slice::from_raw_parts(src_data, src_len) };
    let oti = make_oti(k, symbol_size);
    let inner = SourceBlockEncoder::with_encoding_plan(sbn, &oti, src_slice, &plan_ref.inner);
    Box::into_raw(Box::new(RaptorqSimEncoder {
        inner,
        k,
        symbol_size,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_sim_encoder_repair_one(
    enc: *const RaptorqSimEncoder,
    esi: u32,
    out_data: *mut u8,
    out_len: usize,
) -> i32 {
    if enc.is_null() || out_data.is_null() {
        return RAPTORQ_SIM_INVALID_INPUT;
    }
    let enc_ref = unsafe { &*enc };
    let ss = enc_ref.symbol_size as usize;
    if ss == 0 || ss > MAX_SLICE_BYTES || out_len < ss {
        return RAPTORQ_SIM_INVALID_INPUT;
    }
    if esi < (enc_ref.k as u32) || esi > MAX_ESI {
        return RAPTORQ_SIM_UNSUPPORTED_ESI;
    }
    let repair_id = esi - (enc_ref.k as u32);
    let packets = enc_ref.inner.repair_packets(repair_id, 1);
    if packets.len() != 1 || packets[0].data().len() != ss {
        return RAPTORQ_SIM_INVALID_INPUT;
    }
    let out_slice = unsafe { slice::from_raw_parts_mut(out_data, ss) };
    out_slice.copy_from_slice(packets[0].data());
    RAPTORQ_SIM_OK
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_sim_encoder_free(enc: *mut RaptorqSimEncoder) {
    if !enc.is_null() {
        drop(unsafe { Box::from_raw(enc) });
    }
}

#[no_mangle]
pub extern "C" fn raptorq_sim_decoder_create(
    sbn: u8,
    k: u16,
    symbol_size: u16,
) -> *mut RaptorqSimDecoder {
    if k == 0 || symbol_size == 0 || (k as u32) > MAX_K {
        return std::ptr::null_mut();
    }
    let block_len_usize = match checked_block_len(k, symbol_size) {
        Some(n) => n,
        None => return std::ptr::null_mut(),
    };
    let oti = make_oti(k, symbol_size);
    let block_len = block_len_usize as u64;
    let inner = SourceBlockDecoder::new(sbn, &oti, block_len);
    Box::into_raw(Box::new(RaptorqSimDecoder {
        inner,
        sbn,
        k,
        symbol_size,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_sim_decoder_add_packet(
    dec: *mut RaptorqSimDecoder,
    esi: u32,
    data: *const u8,
    data_len: usize,
    out_block: *mut u8,
    out_block_len: usize,
) -> i32 {
    if dec.is_null() || data.is_null() || out_block.is_null() {
        return RAPTORQ_SIM_INVALID_INPUT;
    }
    if esi > MAX_ESI {
        return RAPTORQ_SIM_UNSUPPORTED_ESI;
    }
    let dec_ref = unsafe { &mut *dec };
    let ss = dec_ref.symbol_size as usize;
    let expected_block = match checked_block_len(dec_ref.k, dec_ref.symbol_size) {
        Some(n) => n,
        None => return RAPTORQ_SIM_INVALID_INPUT,
    };
    if ss > MAX_SLICE_BYTES || data_len != ss || out_block_len < expected_block {
        return RAPTORQ_SIM_INVALID_INPUT;
    }
    let bytes = unsafe { slice::from_raw_parts(data, ss) };
    let pkt = EncodingPacket::new(PayloadId::new(dec_ref.sbn, esi), bytes.to_vec());
    match dec_ref.inner.decode(std::iter::once(pkt)) {
        Some(recovered) => {
            if recovered.len() < expected_block {
                return RAPTORQ_SIM_INVALID_INPUT;
            }
            let out_slice = unsafe { slice::from_raw_parts_mut(out_block, expected_block) };
            out_slice.copy_from_slice(&recovered[..expected_block]);
            RAPTORQ_SIM_OK
        }
        None => RAPTORQ_SIM_NEED_MORE,
    }
}

#[no_mangle]
pub unsafe extern "C" fn raptorq_sim_decoder_free(dec: *mut RaptorqSimDecoder) {
    if !dec.is_null() {
        drop(unsafe { Box::from_raw(dec) });
    }
}
