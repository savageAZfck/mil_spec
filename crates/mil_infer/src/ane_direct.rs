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

static DEVICE_DUMMY: u8 = 0;

/// An open DirectPath user client (`H1xANELoadBalancer`, type 1).
pub struct DirectClient {
    conn: u32,
}

impl DirectClient {
    pub fn open(program_handle: u64) -> Result<Self, String> {
        let name = CString::new("H1xANELoadBalancer").unwrap();
        let matching = unsafe { IOServiceMatching(name.as_ptr()) };
        if matching.is_null() {
            return Err("IOServiceMatching failed".into());
        }
        let service = unsafe { IOServiceGetMatchingService(0, matching) };
        if service == 0 {
            return Err("H1xANELoadBalancer service not found".into());
        }
        let mut conn = 0u32;
        let kr = unsafe { IOServiceOpen(service, mach_task_self_, 1, &mut conn) };
        unsafe { IOObjectRelease(service) };
        if kr != KERN_SUCCESS {
            return Err(format!("IOServiceOpen failed: 0x{kr:x}"));
        }

        let mut dev = [0u8; 0x88];
        dev[0..8].copy_from_slice(&program_handle.to_le_bytes());
        let dummy = &DEVICE_DUMMY as *const u8 as u64;
        dev[8..16].copy_from_slice(&dummy.to_le_bytes());
        dev[0x10..0x18].copy_from_slice(&dummy.to_le_bytes());
        dev[0x18..0x20].copy_from_slice(&10_000u64.to_le_bytes());
        dev[0x68..0x70].copy_from_slice(&10_000u64.to_le_bytes());
        dev[0x70..0x78].copy_from_slice(&0x4_0000_0000u64.to_le_bytes());

        let mut out_sz = dev.len();
        let kr = unsafe {
            IOConnectCallStructMethod(conn, 0, dev.as_ptr() as *const c_void, dev.len(), dev.as_mut_ptr() as *mut c_void, &mut out_sz)
        };
        if kr != KERN_SUCCESS {
            unsafe { IOServiceClose(conn) };
            return Err(format!("DeviceOpen failed: 0x{kr:x}"));
        }
        if out_sz != dev.len() || (dev[0x1c] & 1) != 0 || dev[0x7a] != 1 || (dev[0x79] & 1) == 0 {
            unsafe { IOServiceClose(conn) };
            return Err(format!(
                "DirectPath unavailable (mode=0x{:x} b79=0x{:x} b7a=0x{:x})",
                dev[0x1c], dev[0x79], dev[0x7a]
            ));
        }
        Ok(Self { conn })
    }

    /// Submit one inference via selector 2 (`ANE_ProgramSendRequest`).
    pub fn eval(
        &self,
        program_handle: u64,
        inputs: &[*mut c_void],
        outputs: &[*mut c_void],
    ) -> Result<(), String> {
        if inputs.is_empty() || outputs.is_empty() {
            return Err("direct eval needs at least one input and output".into());
        }
        let mut req = [0u8; 0xc50];
        req[0..8].copy_from_slice(&program_handle.to_le_bytes());
        // sequence number at +8 stays 0; +0x10 = 2 (io category/qos field)
        req[0x10..0x14].copy_from_slice(&2u32.to_le_bytes());
        let nin = inputs.len() as u32;
        req[0x20..0x24].copy_from_slice(&nin.to_le_bytes());
        let mut off = 0x24;
        for s in inputs {
            let id = unsafe { IOSurfaceGetID(*s) };
            req[off..off + 4].copy_from_slice(&id.to_le_bytes());
            off += 4;
        }
        for s in outputs {
            let id = unsafe { IOSurfaceGetID(*s) };
            if off + 4 > 0x81c {
                return Err("too many IO surfaces".into());
            }
            req[off..off + 4].copy_from_slice(&id.to_le_bytes());
            off += 4;
        }
        let nout = outputs.len() as u32;
        req[0x424..0x428].copy_from_slice(&(nin.saturating_sub(1)).to_le_bytes());
        req[0x81c..0x820].copy_from_slice(&nout.to_le_bytes());
        // timeout in microseconds
        req[0xc40..0xc44].copy_from_slice(&100_000u32.to_le_bytes());

        let mut wake = 0u32;
        let task = unsafe { mach_task_self_ };
        let kr = unsafe { mach_port_allocate(task, MACH_PORT_RIGHT_RECEIVE, &mut wake) };
        if kr != KERN_SUCCESS {
            return Err(format!("mach_port_allocate failed: 0x{kr:x}"));
        }
        unsafe { mach_port_insert_right(task, wake, wake, MACH_MSG_TYPE_MAKE_SEND) };

        let scalar_in = 1u64;
        let mut out_struct = [0u8; 0x40];
        let mut out_struct_sz = out_struct.len();
        let kr = unsafe {
            IOConnectCallAsyncMethod(
                self.conn,
                2,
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

        // The driver writes the 64-byte response directly; wait for its
        // completion status byte if it is not already set.
        let deadline = Instant::now() + Duration::from_secs(5);
        while out_struct[0x18] == 0 {
            if Instant::now() >= deadline {
                unsafe { mach_port_deallocate(task, wake) };
                return Err("ProgramSendRequest timed out".into());
            }
            std::thread::sleep(Duration::from_micros(50));
        }
        unsafe { mach_port_deallocate(task, wake) };

        let echoed = u64::from_le_bytes(out_struct[8..16].try_into().unwrap());
        if echoed != 0 && echoed != program_handle {
            return Err(format!("ProgramSendRequest token mismatch: 0x{echoed:x}"));
        }
        Ok(())
    }
}

impl Drop for DirectClient {
    fn drop(&mut self) {
        let mut zero = 0u64;
        let mut out = 0u32;
        unsafe {
            IOConnectCallAsyncMethod(
                self.conn, 1, 0, std::ptr::null_mut(), 0, &mut zero, 0, std::ptr::null(), 0,
                std::ptr::null_mut(), &mut out, std::ptr::null_mut(), std::ptr::null_mut(),
            );
            IOServiceClose(self.conn);
        }
    }
}
