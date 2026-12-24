//! Pure user-space H1xANELoadBalancer DirectPath client.
//!
//! Uses only public IOKit (`IOServiceOpen`, `IOConnectCallStructMethod`,
//! `IOConnectCallAsyncMethod`) and public IOSurface (`IOSurfaceGetID`).
//! Program lifecycle still comes from `aned` over XPC; per-inference
//! dispatch goes straight to the kernel user client.

use std::ffi::{c_char, c_void, CString};
use std::time::{Duration, Instant};

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
    fn IOServiceOpen(service: u32, task: u32, kind: u32, conn: *mut u32) -> i32;
    fn IOServiceClose(conn: u32) -> i32;
    fn IOObjectRelease(obj: u32) -> i32;
    fn IOConnectCallStructMethod(
        conn: u32,
        selector: u32,
        input: *const c_void,
        input_cnt: usize,
        output: *mut c_void,
        output_cnt: *mut usize,
    ) -> i32;
    fn IOConnectCallAsyncMethod(
        conn: u32,
        selector: u32,
        wake_port: u32,
        reference: *mut u64,
        reference_cnt: u32,
        input: *const u64,
        input_cnt: u32,
        input_struct: *const c_void,
        input_struct_cnt: usize,
        output: *mut u64,
        output_cnt: *mut u32,
        output_struct: *mut c_void,
        output_struct_cnt: *mut usize,
    ) -> i32;
}

#[link(name = "IOSurface", kind = "framework")]
extern "C" {
    fn IOSurfaceGetID(surface: *mut c_void) -> u32;
}

extern "C" {
    static mach_task_self_: u32;
    fn mach_port_allocate(task: u32, right: u32, name: *mut u32) -> i32;
    fn mach_port_insert_right(task: u32, name: u32, poly: u32, poly_poly: u32) -> i32;
    fn mach_port_deallocate(task: u32, name: u32) -> i32;
}

const MACH_PORT_RIGHT_RECEIVE: u32 = 1;
const MACH_MSG_TYPE_MAKE_SEND: u32 = 20;
const KERN_SUCCESS: i32 = 0;

const LOAD_BALANCER_SERVICE: &str = "H1xANELoadBalancer";
const IOSERVICE_OPEN_TYPE: u32 = 1;
const DEVICE_OPEN_SELECTOR: u32 = 0;
const SUBMIT_SELECTOR: u32 = 2;

const DEVICE_OPEN_SIZE: usize = 0x88; // 136 bytes
const DEVICE_OFF_PROGRAM_HANDLE: usize = 0x00;
const DEVICE_OFF_CALLBACK: usize = 0x08;
const DEVICE_OFF_CONTEXT: usize = 0x10;
const DEVICE_OFF_TIMEOUT_A: usize = 0x18;
const DEVICE_OFF_TIMEOUT_B: usize = 0x68;
const DEVICE_OFF_FLAGS: usize = 0x70;
const DEVICE_TIMEOUT_US: u64 = 10_000;
const DEVICE_FLAGS: u64 = 0x4_0000_0000;
const DEVICE_OUT_MODE: usize = 0x1c;
const DEVICE_OUT_BYTE_79: usize = 0x79;
const DEVICE_OUT_BYTE_7A: usize = 0x7a;

const PROGRAM_REQUEST_SIZE: usize = 0xc50;
const REQ_OFF_PROGRAM_HANDLE: usize = 0x00;
const REQ_OFF_SEQUENCE: usize = 0x08;
const REQ_OFF_QOS: usize = 0x10;
const REQ_OFF_PROCEDURE: usize = 0x1c;
const REQ_OFF_INPUT_COUNT: usize = 0x20;
const REQ_OFF_SURFACE_IDS: usize = 0x24;
const REQ_OFF_EXTRA_INPUTS: usize = 0x424;
const REQ_OFF_OUTPUT_COUNT: usize = 0x81c;
const REQ_OFF_TIMEOUT_US: usize = 0xc40;
const REQ_QOS_VALUE: u32 = 2;
const REQ_TIMEOUT_US: u32 = 100_000;

/// Maximum number of u32 surface IDs before the fixed +0x424 field.
const MAX_SURFACE_IDS: usize = (REQ_OFF_EXTRA_INPUTS - REQ_OFF_SURFACE_IDS) / 4;

const PROGRAM_RESPONSE_SIZE: usize = 0x40; // 64 bytes
const RESP_OFF_PROGRAM_TOKEN: usize = 0x08;
const RESP_OFF_STATUS: usize = 0x18;
const RESP_STATUS_OK: u32 = 1;

static DEVICE_DUMMY: u8 = 0;

fn build_device_open_request(program_handle: u64, callback: u64, context: u64) -> [u8; DEVICE_OPEN_SIZE] {
    let mut dev = [0u8; DEVICE_OPEN_SIZE];
    dev[DEVICE_OFF_PROGRAM_HANDLE..DEVICE_OFF_PROGRAM_HANDLE + 8]
        .copy_from_slice(&program_handle.to_le_bytes());
    dev[DEVICE_OFF_CALLBACK..DEVICE_OFF_CALLBACK + 8].copy_from_slice(&callback.to_le_bytes());
    dev[DEVICE_OFF_CONTEXT..DEVICE_OFF_CONTEXT + 8].copy_from_slice(&context.to_le_bytes());
    dev[DEVICE_OFF_TIMEOUT_A..DEVICE_OFF_TIMEOUT_A + 8]
        .copy_from_slice(&DEVICE_TIMEOUT_US.to_le_bytes());
    dev[DEVICE_OFF_TIMEOUT_B..DEVICE_OFF_TIMEOUT_B + 8]
        .copy_from_slice(&DEVICE_TIMEOUT_US.to_le_bytes());
    dev[DEVICE_OFF_FLAGS..DEVICE_OFF_FLAGS + 8].copy_from_slice(&DEVICE_FLAGS.to_le_bytes());
    dev
}

fn validate_device_open_response(dev: &[u8], out_sz: usize) -> Result<(), String> {
    if dev.len() != DEVICE_OPEN_SIZE || out_sz != DEVICE_OPEN_SIZE {
        return Err(format!(
            "DeviceOpen size mismatch: in={} out={out_sz}",
            dev.len()
        ));
    }
    if (dev[DEVICE_OUT_MODE] & 1) != 0
        || dev[DEVICE_OUT_BYTE_7A] != 1
        || (dev[DEVICE_OUT_BYTE_79] & 1) == 0
    {
        return Err(format!(
            "DirectPath unavailable (mode=0x{:x} b79=0x{:x} b7a=0x{:x})",
            dev[DEVICE_OUT_MODE], dev[DEVICE_OUT_BYTE_79], dev[DEVICE_OUT_BYTE_7A]
        ));
    }
    Ok(())
}

fn validate_surface_id(id: u32, role: &str, index: usize) -> Result<u32, String> {
    if id == 0 {
        return Err(format!("invalid {role} IOSurface ID at slot {index}: 0"));
    }
    Ok(id)
}

fn resolve_surface_ids(surfs: &[*mut c_void], role: &str) -> Result<Vec<u32>, String> {
    let mut ids = Vec::with_capacity(surfs.len());
    for (i, ptr) in surfs.iter().enumerate() {
        if ptr.is_null() {
            return Err(format!("missing {role} IOSurface pointer at slot {i}"));
        }
        let id = unsafe { IOSurfaceGetID(*ptr) };
        ids.push(validate_surface_id(id, role, i)?);
    }
    Ok(ids)
}

fn build_submission_request(
    program_handle: u64,
    proc: u64,
    input_ids: &[u32],
    output_ids: &[u32],
) -> Result<[u8; PROGRAM_REQUEST_SIZE], String> {
    if proc > u32::MAX as u64 {
        return Err(format!(
            "procedure index overflow: {proc} (max {})",
            u32::MAX
        ));
    }
    if input_ids.is_empty() {
        return Err("direct eval needs at least one input surface ID".into());
    }
    if output_ids.is_empty() {
        return Err("direct eval needs at least one output surface ID".into());
    }
    let total = input_ids
        .len()
        .checked_add(output_ids.len())
        .ok_or_else(|| "IO surface count overflow".to_string())?;
    if total > MAX_SURFACE_IDS {
        return Err(format!(
            "too many IO surfaces: {total} (max {MAX_SURFACE_IDS})"
        ));
    }
    for (i, &id) in input_ids.iter().enumerate() {
        validate_surface_id(id, "input", i)?;
    }
    for (i, &id) in output_ids.iter().enumerate() {
        validate_surface_id(id, "output", i)?;
    }
    if input_ids.len() > u32::MAX as usize || output_ids.len() > u32::MAX as usize {
        return Err("IO surface count overflow".into());
    }

    let mut req = [0u8; PROGRAM_REQUEST_SIZE];
    req[REQ_OFF_PROGRAM_HANDLE..REQ_OFF_PROGRAM_HANDLE + 8]
        .copy_from_slice(&program_handle.to_le_bytes());
    req[REQ_OFF_SEQUENCE..REQ_OFF_SEQUENCE + 8].copy_from_slice(&0u64.to_le_bytes());
    req[REQ_OFF_QOS..REQ_OFF_QOS + 4].copy_from_slice(&REQ_QOS_VALUE.to_le_bytes());
    req[REQ_OFF_PROCEDURE..REQ_OFF_PROCEDURE + 4]
        .copy_from_slice(&(proc as u32).to_le_bytes());
    let nin = input_ids.len() as u32;
    req[REQ_OFF_INPUT_COUNT..REQ_OFF_INPUT_COUNT + 4].copy_from_slice(&nin.to_le_bytes());

    let mut off = REQ_OFF_SURFACE_IDS;
    for &id in input_ids {
        req[off..off + 4].copy_from_slice(&id.to_le_bytes());
        off += 4;
    }
    for &id in output_ids {
        req[off..off + 4].copy_from_slice(&id.to_le_bytes());
        off += 4;
    }
    let extra_inputs = nin.saturating_sub(1);
    req[REQ_OFF_EXTRA_INPUTS..REQ_OFF_EXTRA_INPUTS + 4]
        .copy_from_slice(&extra_inputs.to_le_bytes());
    let nout = output_ids.len() as u32;
    req[REQ_OFF_OUTPUT_COUNT..REQ_OFF_OUTPUT_COUNT + 4]
        .copy_from_slice(&nout.to_le_bytes());
    req[REQ_OFF_TIMEOUT_US..REQ_OFF_TIMEOUT_US + 4]
        .copy_from_slice(&REQ_TIMEOUT_US.to_le_bytes());
    Ok(req)
}

fn response_status(resp: &[u8; PROGRAM_RESPONSE_SIZE]) -> u32 {
    u32::from_le_bytes(
        resp[RESP_OFF_STATUS..RESP_OFF_STATUS + 4]
            .try_into()
            .unwrap(),
    )
}

fn parse_submission_response(
    resp: &[u8],
    out_sz: usize,
    program_handle: u64,
) -> Result<(), String> {
    if resp.len() != PROGRAM_RESPONSE_SIZE || out_sz != PROGRAM_RESPONSE_SIZE {
        return Err(format!(
            "ProgramSendRequest response size mismatch: buf={} out={out_sz}",
            resp.len()
        ));
    }
    let status = u32::from_le_bytes(
        resp[RESP_OFF_STATUS..RESP_OFF_STATUS + 4]
            .try_into()
            .unwrap(),
    );
    if status == 0 {
        return Err("ProgramSendRequest incomplete: status=0".into());
    }
    if status != RESP_STATUS_OK {
        return Err(format!("ProgramSendRequest failed: status={status}"));
    }
    let echoed = u64::from_le_bytes(
        resp[RESP_OFF_PROGRAM_TOKEN..RESP_OFF_PROGRAM_TOKEN + 8]
            .try_into()
            .unwrap(),
    );
    if echoed != 0 && echoed != program_handle {
        return Err(format!("ProgramSendRequest token mismatch: 0x{echoed:x}"));
    }
    Ok(())
}

/// An open DirectPath user client (`H1xANELoadBalancer`, type 1).
pub struct DirectClient {
    conn: u32,
}

impl DirectClient {
    pub fn open(program_handle: u64) -> Result<Self, String> {
        let name = CString::new(LOAD_BALANCER_SERVICE).unwrap();
        let matching = unsafe { IOServiceMatching(name.as_ptr()) };
        if matching.is_null() {
            return Err("IOServiceMatching failed".into());
        }
        let service = unsafe { IOServiceGetMatchingService(0, matching) };
        if service == 0 {
            return Err("H1xANELoadBalancer service not found".into());
        }
        let mut conn = 0u32;
        let kr = unsafe { IOServiceOpen(service, mach_task_self_, IOSERVICE_OPEN_TYPE, &mut conn) };
        unsafe { IOObjectRelease(service) };
        if kr != KERN_SUCCESS {
            return Err(format!("IOServiceOpen failed: 0x{kr:x}"));
        }

        let dummy = &DEVICE_DUMMY as *const u8 as u64;
        let mut dev = build_device_open_request(program_handle, dummy, dummy);
        let mut out_sz = dev.len();
        let kr = unsafe {
            IOConnectCallStructMethod(
                conn,
                DEVICE_OPEN_SELECTOR,
                dev.as_ptr() as *const c_void,
                dev.len(),
                dev.as_mut_ptr() as *mut c_void,
                &mut out_sz,
            )
        };
        if kr != KERN_SUCCESS {
            unsafe { IOServiceClose(conn) };
            return Err(format!("DeviceOpen failed: 0x{kr:x}"));
        }
        if let Err(e) = validate_device_open_response(&dev, out_sz) {
            unsafe { IOServiceClose(conn) };
            return Err(e);
        }
        Ok(Self { conn })
    }

    /// Submit one inference via selector 2 (`ANE_ProgramSendRequest`).
    pub fn eval(
        &self,
        program_handle: u64,
        proc: u64,
        inputs: &[*mut c_void],
        outputs: &[*mut c_void],
    ) -> Result<(), String> {
        // Resolve and validate every surface before touching the driver.
        let input_ids = resolve_surface_ids(inputs, "input")?;
        let output_ids = resolve_surface_ids(outputs, "output")?;
        let req = build_submission_request(program_handle, proc, &input_ids, &output_ids)?;

        let mut wake = 0u32;
        let task = unsafe { mach_task_self_ };
        let kr = unsafe { mach_port_allocate(task, MACH_PORT_RIGHT_RECEIVE, &mut wake) };
        if kr != KERN_SUCCESS {
            return Err(format!("mach_port_allocate failed: 0x{kr:x}"));
        }
        unsafe { mach_port_insert_right(task, wake, wake, MACH_MSG_TYPE_MAKE_SEND) };

        let scalar_in = 1u64;
        let mut out_struct = [0u8; PROGRAM_RESPONSE_SIZE];
        let mut out_struct_sz = out_struct.len();
        let kr = unsafe {
            IOConnectCallAsyncMethod(
                self.conn,
                SUBMIT_SELECTOR,
                wake,
                std::ptr::null_mut(),
                0,
                &scalar_in,
                1,
                req.as_ptr() as *const c_void,
                req.len(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                out_struct.as_mut_ptr() as *mut c_void,
                &mut out_struct_sz,
            )
        };
        if kr != KERN_SUCCESS {
            unsafe { mach_port_deallocate(task, wake) };
            return Err(format!("ProgramSendRequest failed: 0x{kr:x}"));
        }

        let deadline = Instant::now() + Duration::from_secs(5);
        while response_status(&out_struct) == 0 {
            if Instant::now() >= deadline {
                unsafe { mach_port_deallocate(task, wake) };
                return Err("ProgramSendRequest timed out".into());
            }
            std::thread::sleep(Duration::from_micros(50));
        }
        unsafe { mach_port_deallocate(task, wake) };
        parse_submission_response(&out_struct, out_struct_sz, program_handle)
    }
}

impl Drop for DirectClient {
    fn drop(&mut self) {
        let mut zero = 0u64;
        let mut out = 0u32;
        unsafe {
            IOConnectCallAsyncMethod(
                self.conn,
                1,
                0,
                std::ptr::null_mut(),
                0,
                &zero,
                0,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                &mut out,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            IOServiceClose(self.conn);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u32_at(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn u64_at(buf: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    }

    #[test]
    fn abi_constants_match_recovered_layout() {
        assert_eq!(LOAD_BALANCER_SERVICE, "H1xANELoadBalancer");
        assert_eq!(IOSERVICE_OPEN_TYPE, 1);
        assert_eq!(DEVICE_OPEN_SELECTOR, 0);
        assert_eq!(SUBMIT_SELECTOR, 2);
        assert_eq!(DEVICE_OPEN_SIZE, 136);
        assert_eq!(PROGRAM_REQUEST_SIZE, 0xc50);
        assert_eq!(PROGRAM_RESPONSE_SIZE, 64);
    }

    #[test]
    fn device_open_request_exact_layout() {
        let ph = 0x1122_3344_5566_7788u64;
        let cb = 0x0000_0001_0000_2000u64;
        let ctx = 0x0000_0003_0000_4000u64;
        let req = build_device_open_request(ph, cb, ctx);
        assert_eq!(req.len(), 136);
        assert_eq!(u64_at(&req, 0x00), ph);
        assert_eq!(u64_at(&req, 0x08), cb);
        assert_eq!(u64_at(&req, 0x10), ctx);
        assert_eq!(u64_at(&req, 0x18), 10_000);
        assert_eq!(u64_at(&req, 0x68), 10_000);
        assert_eq!(u64_at(&req, 0x70), 0x4_0000_0000);
        // All bytes outside the recovered fields stay zero.
        for (i, &b) in req.iter().enumerate() {
            let known = (0x00..0x20).contains(&i)
                || (0x68..0x70).contains(&i)
                || (0x70..0x78).contains(&i);
            if !known {
                assert_eq!(b, 0, "unexpected non-zero byte at 0x{i:x}");
            }
        }
    }

    #[test]
    fn device_open_response_validation() {
        let mut resp = [0u8; DEVICE_OPEN_SIZE];
        resp[DEVICE_OUT_MODE] = 0;
        resp[DEVICE_OUT_BYTE_79] = 1;
        resp[DEVICE_OUT_BYTE_7A] = 1;
        assert!(validate_device_open_response(&resp, DEVICE_OPEN_SIZE).is_ok());

        assert!(validate_device_open_response(&resp, DEVICE_OPEN_SIZE - 1).is_err());
        assert!(validate_device_open_response(&resp[..DEVICE_OPEN_SIZE - 1], DEVICE_OPEN_SIZE).is_err());

        let mut bad = resp;
        bad[DEVICE_OUT_MODE] = 1;
        assert!(validate_device_open_response(&bad, DEVICE_OPEN_SIZE)
            .unwrap_err()
            .contains("DirectPath unavailable"));

        let mut bad = resp;
        bad[DEVICE_OUT_BYTE_79] = 0;
        assert!(validate_device_open_response(&bad, DEVICE_OPEN_SIZE).is_err());

        let mut bad = resp;
        bad[DEVICE_OUT_BYTE_7A] = 0;
        assert!(validate_device_open_response(&bad, DEVICE_OPEN_SIZE).is_err());
    }

    #[test]
    fn submission_request_exact_layout_single_input() {
        let ph = 0x0000_0000_0088_b543u64;
        let req = build_submission_request(ph, 0, &[0x320], &[0x321]).unwrap();
        assert_eq!(req.len(), 0xc50);
        assert_eq!(u64_at(&req, REQ_OFF_PROGRAM_HANDLE), ph);
        assert_eq!(u64_at(&req, REQ_OFF_SEQUENCE), 0);
        assert_eq!(u32_at(&req, REQ_OFF_QOS), 2);
        assert_eq!(u32_at(&req, 0x14), 0);
        assert_eq!(u32_at(&req, 0x18), 0);
        assert_eq!(u32_at(&req, REQ_OFF_PROCEDURE), 0);
        assert_eq!(u32_at(&req, REQ_OFF_INPUT_COUNT), 1);
        assert_eq!(u32_at(&req, 0x24), 0x320);
        assert_eq!(u32_at(&req, 0x28), 0x321);
        assert_eq!(u32_at(&req, REQ_OFF_EXTRA_INPUTS), 0);
        assert_eq!(u32_at(&req, REQ_OFF_OUTPUT_COUNT), 1);
        assert_eq!(u32_at(&req, REQ_OFF_TIMEOUT_US), 100_000);

        for (i, &b) in req.iter().enumerate() {
            let known = (0x00..0x14).contains(&i)
                || (0x20..0x2c).contains(&i)
                || (0x424..0x428).contains(&i)
                || (0x81c..0x820).contains(&i)
                || (0xc40..0xc44).contains(&i);
            if !known {
                assert_eq!(b, 0, "unexpected non-zero byte at 0x{i:x}");
            }
        }
    }

    #[test]
    fn submission_request_packs_ioname_1_input_slot_order() {
        // ioname_r2_reference.hwx: one input "yy", one output "xx@output".
        let req = build_submission_request(0x88b543, 0, &[1398], &[1399]).unwrap();
        assert_eq!(u32_at(&req, REQ_OFF_INPUT_COUNT), 1);
        assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS), 1398);
        assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS + 4), 1399);
        assert_eq!(u32_at(&req, REQ_OFF_EXTRA_INPUTS), 0);
        assert_eq!(u32_at(&req, REQ_OFF_OUTPUT_COUNT), 1);
    }

    #[test]
    fn submission_request_packs_add4d64_2_input_slot_order() {
        // Captured from add4d64_skeleton.hwx: inputs x,y -> outputs z.
        let ph = 8_959_299u64; // 0x88b543
        let req = build_submission_request(ph, 0, &[1398, 1399], &[1400]).unwrap();
        assert_eq!(u32_at(&req, REQ_OFF_INPUT_COUNT), 2);
        assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS), 1398);
        assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS + 4), 1399);
        assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS + 8), 1400);
        assert_eq!(u32_at(&req, REQ_OFF_EXTRA_INPUTS), 1);
        assert_eq!(u32_at(&req, REQ_OFF_OUTPUT_COUNT), 1);
        assert_eq!(u32_at(&req, REQ_OFF_TIMEOUT_US), 100_000);
    }

    #[test]
    fn submission_request_packs_attnv_2_input_slot_order() {
        // attnv_64x64_skeleton.hwx: inputs s,v -> output z.
        let req = build_submission_request(0x88b600, 0, &[0x600, 0x601], &[0x602]).unwrap();
        assert_eq!(u32_at(&req, REQ_OFF_INPUT_COUNT), 2);
        assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS), 0x600);
        assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS + 4), 0x601);
        assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS + 8), 0x602);
        assert_eq!(u32_at(&req, REQ_OFF_EXTRA_INPUTS), 1);
        assert_eq!(u32_at(&req, REQ_OFF_OUTPUT_COUNT), 1);
    }

    #[test]
    fn missing_or_invalid_surface_ids_fail_before_driver_call() {
        assert_eq!(validate_surface_id(0, "input", 0).unwrap_err(), "invalid input IOSurface ID at slot 0: 0");
        assert_eq!(validate_surface_id(0, "output", 2).unwrap_err(), "invalid output IOSurface ID at slot 2: 0");

        let null = std::ptr::null_mut::<c_void>();
        assert!(resolve_surface_ids(&[null], "input").is_err());
        assert!(resolve_surface_ids(&[], "output").is_ok());
        assert!(resolve_surface_ids(&[null, null], "input").is_err());

        assert!(build_submission_request(1, 0, &[], &[2]).is_err());
        assert!(build_submission_request(1, 0, &[2], &[]).is_err());
        assert!(build_submission_request(1, 0, &[0], &[2]).is_err());
        assert!(build_submission_request(1, 0, &[2], &[0]).is_err());
        assert!(build_submission_request(1, 0, &[2, 0], &[3]).is_err());
        assert!(build_submission_request(1, 0, &[2], &[3, 0]).is_err());

        let too_many_in = vec![1u32; MAX_SURFACE_IDS];
        assert!(build_submission_request(1, 0, &too_many_in, &[2]).is_err());
        let max_inputs = vec![1u32; MAX_SURFACE_IDS - 1];
        assert!(build_submission_request(1, 0, &max_inputs, &[2]).is_ok());
    }

    #[test]
    fn submission_request_writes_procedure_index_without_shifting_surface_ids() {
        for proc in [0u64, 1, 2, 0x1234_5678] {
            let req = build_submission_request(
                0x88b543,
                proc,
                &[1398, 1399],
                &[1400],
            )
            .unwrap();
            assert_eq!(u32_at(&req, REQ_OFF_PROCEDURE), proc as u32);
            assert_eq!(u32_at(&req, 0x14), 0);
            assert_eq!(u32_at(&req, 0x18), 0);
            assert_eq!(u32_at(&req, REQ_OFF_INPUT_COUNT), 2);
            assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS), 1398);
            assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS + 4), 1399);
            assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS + 8), 1400);
            assert_eq!(u32_at(&req, REQ_OFF_EXTRA_INPUTS), 1);
            assert_eq!(u32_at(&req, REQ_OFF_OUTPUT_COUNT), 1);
            assert_eq!(u32_at(&req, REQ_OFF_TIMEOUT_US), 100_000);
        }

        // One-input layout: proc=1 sits at +0x1c, IDs stay at +0x24/+0x28.
        let req = build_submission_request(0x88b543, 1, &[1398], &[1399]).unwrap();
        assert_eq!(u32_at(&req, REQ_OFF_PROCEDURE), 1);
        assert_eq!(u32_at(&req, REQ_OFF_INPUT_COUNT), 1);
        assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS), 1398);
        assert_eq!(u32_at(&req, REQ_OFF_SURFACE_IDS + 4), 1399);

        let err = build_submission_request(1, u32::MAX as u64 + 1, &[2], &[3]).unwrap_err();
        assert!(err.contains("procedure index overflow"), "err={err}");
    }

    #[test]
    fn response_buffer_size_and_status_parsing() {
        assert_eq!(PROGRAM_RESPONSE_SIZE, 64);
        assert_eq!(RESP_OFF_PROGRAM_TOKEN, 0x08);
        assert_eq!(RESP_OFF_STATUS, 0x18);
        assert_eq!(RESP_STATUS_OK, 1);

        let ph = 0x88b543u64;
        let mut resp = [0u8; PROGRAM_RESPONSE_SIZE];
        resp[RESP_OFF_STATUS..RESP_OFF_STATUS + 4].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(u32_at(&resp, 0x18), 1);
        assert_eq!(u64_at(&resp, 0x08), 0);
        assert!(parse_submission_response(&resp, 64, ph).is_ok());

        resp[RESP_OFF_PROGRAM_TOKEN..RESP_OFF_PROGRAM_TOKEN + 8]
            .copy_from_slice(&ph.to_le_bytes());
        assert!(parse_submission_response(&resp, 64, ph).is_ok());

        // Zero status means still pending, never success.
        let pending = [0u8; PROGRAM_RESPONSE_SIZE];
        assert_eq!(response_status(&pending), 0);
        assert!(parse_submission_response(&pending, 64, ph)
            .unwrap_err()
            .contains("incomplete"));

        // Any non-zero status other than 1 is an error.
        for status in [2u32, 0x10, 0xffff_ffff] {
            let mut bad = resp;
            bad[RESP_OFF_STATUS..RESP_OFF_STATUS + 4]
                .copy_from_slice(&status.to_le_bytes());
            assert_eq!(response_status(&bad), status);
            let err = parse_submission_response(&bad, 64, ph).unwrap_err();
            assert!(err.contains(&format!("status={status}")), "err={err}");
        }

        // Token mismatch and wrong response sizes are rejected.
        let mut bad_tok = resp;
        bad_tok[RESP_OFF_PROGRAM_TOKEN..RESP_OFF_PROGRAM_TOKEN + 8]
            .copy_from_slice(&0xdeadbeefu64.to_le_bytes());
        assert!(parse_submission_response(&bad_tok, 64, ph)
            .unwrap_err()
            .contains("token mismatch"));
        assert!(parse_submission_response(&resp, 40, ph)
            .unwrap_err()
            .contains("size mismatch"));
        assert!(parse_submission_response(&resp[..40], 64, ph)
            .unwrap_err()
            .contains("size mismatch"));
    }
}
