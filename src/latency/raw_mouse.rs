//! Windows implementation of [`super::RawMouse`]: a raw-input mouse reader on
//! a dedicated thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::thread::JoinHandle;

/// Running totals of raw mouse motion since the source started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MouseTotals {
    /// Summed raw horizontal counts (positive = right).
    pub dx: i64,
    /// Summed raw vertical counts (positive = down, as reported by Windows).
    pub dy: i64,
    /// Number of WM_INPUT mouse-move packets received.
    pub packets: u64,
}

/// Motion between two [`MouseTotals`] snapshots, produced by
/// [`MouseTotals::since`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MouseDelta {
    /// Horizontal counts between the snapshots (positive = right).
    pub dx: i64,
    /// Vertical counts between the snapshots (positive = down, as reported by
    /// Windows).
    pub dy: i64,
}

impl MouseTotals {
    /// Motion from `earlier` to `self` (component-wise difference,
    /// saturating).
    pub fn since(self, earlier: MouseTotals) -> MouseDelta {
        MouseDelta {
            dx: self.dx.saturating_sub(earlier.dx),
            dy: self.dy.saturating_sub(earlier.dy),
        }
    }
}

/// A raw-input mouse reader on a dedicated thread.
///
/// [`RawMouse::start`] creates a message-only window on the new thread,
/// registers it for raw mouse input, and pumps its message loop there. The
/// thread accumulates every relative mouse move into atomics, so
/// [`RawMouse::totals`] is a lock-free snapshot that never blocks and never
/// waits on the thread.
///
/// Windows gives one window per process each raw-input device class; starting
/// a reader therefore redirects mouse raw input away from winit's window, and
/// winit's `DeviceEvent::MouseMotion` stops arriving while the [`RawMouse`] is
/// alive. See the [module docs](crate::latency) for the full caveat.
///
/// Dropping the [`RawMouse`] posts `WM_CLOSE` to the reader's window and
/// joins the thread, so the thread never outlives its handle.
pub struct RawMouse {
    dx: Arc<AtomicI64>,
    dy: Arc<AtomicI64>,
    packets: Arc<AtomicU64>,
    handle: Option<JoinHandle<()>>,
    /// The reader thread's message-only window, used by `Drop` to request the
    /// quit (`WM_CLOSE` -> `WM_DESTROY` -> `PostQuitMessage`).
    hwnd: isize,
}

impl RawMouse {
    /// Start the reader. Returns `None` if any Win32 step fails (window class
    /// registration, window creation, raw-input registration) or if the
    /// platform is not Windows.
    #[cfg(windows)]
    pub fn start() -> Option<RawMouse> {
        imp::start()
    }

    /// Non-Windows platforms have no raw input; the reader simply does not
    /// start and the totals stay zero.
    #[cfg(not(windows))]
    pub fn start() -> Option<RawMouse> {
        None
    }

    /// Lock-free snapshot of the running totals (atomics; never blocks).
    pub fn totals(&self) -> MouseTotals {
        // Acquire the packet count first, then the motion totals: every
        // writer adds its motion before releasing the packet count, so any
        // packet we observe carries at least the motion we read after it.
        let packets = self.packets.load(Ordering::Acquire);
        let dx = self.dx.load(Ordering::Relaxed);
        let dy = self.dy.load(Ordering::Relaxed);
        MouseTotals { dx, dy, packets }
    }
}

impl Drop for RawMouse {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            unsafe { imp::post_close(self.hwnd) };
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

// The reader handle must cross threads: the atomics are thread-safe and the
// join handle is `Send`, but assert it explicitly so a future field cannot
// quietly break it.
const fn _assert_send_sync<T: Send + Sync>() {}
const _: () = _assert_send_sync::<RawMouse>();

#[cfg(windows)]
#[allow(clippy::upper_case_acronyms)] // Win32 names: HWND, RAWMOUSE, ...
mod imp {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, mpsc};
    use std::thread;

    use super::RawMouse;

    type HWND = isize;
    type WPARAM = usize;
    type LPARAM = isize;
    type LRESULT = isize;

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const HWND_MESSAGE: isize = -3;
    const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;

    const WM_CLOSE: u32 = 0x0010;
    const WM_DESTROY: u32 = 0x0002;
    const WM_INPUT: u32 = 0x00FF;

    const RIM_TYPEMOUSE: u32 = 0;
    const RID_INPUT: u32 = 0x1000_0003;
    const RIDEV_INPUTSINK: u32 = 0x0000_0100;
    const MOUSE_MOVE_ABSOLUTE: u16 = 0x0001;

    const WS_EX_TOPMOST: u32 = 0x0000_0008;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassExW(lpwcx: *const WNDCLASSEXW) -> u16;
        fn UnregisterClassW(lpwcx: *const u16, hinstance: *mut c_void) -> i32;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lpwcx_name: *const u16,
            lwindow_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            hwnd_parent: HWND,
            h_menu: *mut c_void,
            h_instance: *mut c_void,
            lp_param: *mut c_void,
        ) -> HWND;
        fn DestroyWindow(hwnd: HWND) -> i32;
        fn DefWindowProcW(hwnd: HWND, msg: u32, w_param: WPARAM, l_param: LPARAM) -> LRESULT;
        fn GetMessageW(lp_msg: *mut MSG, hwnd: HWND, w_filter_msg: u32, l_filter_msg: u32) -> i32;
        fn TranslateMessage(lp_msg: *const MSG) -> i32;
        fn DispatchMessageW(lp_msg: *const MSG) -> LRESULT;
        fn PostMessageW(hwnd: HWND, msg: u32, w_param: WPARAM, l_param: LPARAM) -> i32;
        fn PostQuitMessage(exit_code: i32);
        fn RegisterRawInputDevices(
            p_rid: *const RAWINPUTDEVICE,
            ui_num_devices: u32,
            cb_size: u32,
        ) -> i32;
        fn GetRawInputData(
            h_raw_input: *mut c_void,
            ui_command: u32,
            p_data: *mut c_void,
            pcb_size: *mut u32,
            cb_header_size: u32,
        ) -> u32;
        fn SetWindowLongPtrW(hwnd: HWND, n_index: i32, dw_new_long: isize) -> isize;
        fn GetModuleHandleW(lp_name: *const u16) -> *mut c_void;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcessId() -> u32;
    }

    #[repr(C)]
    struct POINT {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[allow(dead_code)]
    struct MSG {
        hwnd: HWND,
        message: u32,
        w_param: WPARAM,
        l_param: LPARAM,
        time: u32,
        pt: POINT,
    }

    #[repr(C)]
    struct WNDCLASSEXW {
        cb_size: u32,
        style: u32,
        lp_fn_wnd_proc: Option<unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT>,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: *mut c_void,
        h_icon: *mut c_void,
        h_cursor: *mut c_void,
        h_br_background: *mut c_void,
        lp_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: *mut c_void,
    }

    /// SDK `RAWINPUTHEADER`. On 64-bit targets this is 32 bytes:
    /// `dwType` + `dwSize` (4 each), then pointer-sized `hDevice`, `wParam`
    /// and `lParam`.
    #[repr(C)]
    pub(super) struct RAWINPUTHEADER {
        dw_type: u32,
        dw_size: u32,
        h_device: *mut c_void,
        w_param: WPARAM,
        l_param: LPARAM,
    }

    /// SDK `RAWMOUSE`. `usFlags` is followed by two bytes of padding so the
    /// button union (4-byte aligned) starts at offset 4; `lLastX` therefore
    /// sits at offset 12.
    #[repr(C)]
    pub(super) struct RAWMOUSE {
        us_flags: u16,
        _pad: u16,
        ul_buttons: u32,
        ul_raw_buttons: u32,
        pub(super) l_last_x: i32,
        l_last_y: i32,
        ul_extra_information: u32,
    }

    #[repr(C)]
    pub(super) struct RAWINPUTDEVICE {
        us_usage_page: u16,
        us_usage: u16,
        dw_flags: u32,
        hwnd_target: HWND,
    }

    /// The raw-input payload buffer. Sized for a mouse packet: header plus
    /// `RAWMOUSE`, both stack-allocated in the window procedure.
    #[repr(C)]
    struct RAWINPUT {
        header: RAWINPUTHEADER,
        mouse: RAWMOUSE,
    }

    const GWLP_USERDATA: i32 = -21;

    /// Shared state handed to the thread and published to the window through
    /// `GWLP_USERDATA`.
    struct ThreadState {
        dx: Arc<AtomicI64>,
        dy: Arc<AtomicI64>,
        packets: Arc<AtomicU64>,
    }

    /// Publish a pointer to the thread state on the window's user data slot.
    /// The window procedure reads it back with `GetWindowLongPtrW`.
    unsafe fn set_user_data(hwnd: HWND, state: *const ThreadState) {
        unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, state as isize) };
    }

    unsafe fn get_user_data(hwnd: HWND) -> *const ThreadState {
        // SetWindowLongPtrW has no getter in this declaration set; the slot is
        // read through the same entry point family via GetWindowLongPtrW.
        unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const ThreadState }
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetWindowLongPtrW(hwnd: HWND, n_index: i32) -> isize;
    }

    /// The window procedure. Runs on the reader thread only.
    extern "system" fn wnd_proc(hwnd: HWND, msg: u32, w_param: WPARAM, l_param: LPARAM) -> LRESULT {
        unsafe {
            match msg {
                WM_INPUT => {
                    let state = get_user_data(hwnd);
                    if !state.is_null() {
                        let mut input: RAWINPUT = std::mem::zeroed();
                        let mut size = size_of::<RAWINPUT>() as u32;
                        let copied = GetRawInputData(
                            l_param as *mut c_void,
                            RID_INPUT,
                            &mut input as *mut RAWINPUT as *mut c_void,
                            &mut size,
                            size_of::<RAWINPUTHEADER>() as u32,
                        );
                        if copied != u32::MAX && input.header.dw_type == RIM_TYPEMOUSE {
                            // Only relative moves count; absolute devices
                            // (tablets, some pens) report positions, not
                            // motion deltas.
                            if input.mouse.us_flags & MOUSE_MOVE_ABSOLUTE == 0 {
                                let state = &*state;
                                state
                                    .dx
                                    .fetch_add(input.mouse.l_last_x as i64, Ordering::Relaxed);
                                state
                                    .dy
                                    .fetch_add(input.mouse.l_last_y as i64, Ordering::Relaxed);
                                state.packets.fetch_add(1, Ordering::Release);
                            }
                        }
                    }
                    DefWindowProcW(hwnd, msg, w_param, l_param)
                }
                WM_CLOSE => {
                    DestroyWindow(hwnd);
                    0
                }
                WM_DESTROY => {
                    PostQuitMessage(0);
                    0
                }
                _ => DefWindowProcW(hwnd, msg, w_param, l_param),
            }
        }
    }

    /// Start the reader thread. Waits for the thread to report that the window
    /// and the raw-input registration succeeded, then returns the handle.
    pub(super) fn start() -> Option<RawMouse> {
        let dx = Arc::new(AtomicI64::new(0));
        let dy = Arc::new(AtomicI64::new(0));
        let packets = Arc::new(AtomicU64::new(0));

        let (ready_tx, ready_rx) = mpsc::channel::<Result<isize, ()>>();

        let thread_dx = Arc::clone(&dx);
        let thread_dy = Arc::clone(&dy);
        let thread_packets = Arc::clone(&packets);

        let handle = thread::Builder::new()
            .name("dream-raw-mouse".to_string())
            .spawn(move || {
                // A unique class name per process and per reader: Windows
                // keeps registered classes process-wide. NUL-terminated.
                static CLASS_COUNTER: AtomicUsize = AtomicUsize::new(0);
                let pid = unsafe { GetCurrentProcessId() };
                let ordinal = CLASS_COUNTER.fetch_add(1, Ordering::Relaxed);
                let class_name: Vec<u16> = format!("DreamRawMouse.{pid}.{ordinal}\0")
                    .encode_utf16()
                    .collect();

                let state = Box::new(ThreadState {
                    dx: thread_dx,
                    dy: thread_dy,
                    packets: thread_packets,
                });
                let state_ref: *const ThreadState = &*state;

                let h_instance = unsafe { GetModuleHandleW(std::ptr::null()) };

                let wc = WNDCLASSEXW {
                    cb_size: size_of::<WNDCLASSEXW>() as u32,
                    style: 0,
                    lp_fn_wnd_proc: Some(wnd_proc),
                    cb_cls_extra: 0,
                    cb_wnd_extra: 0,
                    h_instance,
                    h_icon: std::ptr::null_mut(),
                    h_cursor: std::ptr::null_mut(),
                    h_br_background: std::ptr::null_mut(),
                    lp_menu_name: std::ptr::null(),
                    lpsz_class_name: class_name.as_ptr(),
                    h_icon_sm: std::ptr::null_mut(),
                };

                let atom = unsafe { RegisterClassExW(&wc) };
                if atom == 0 {
                    let _ = ready_tx.send(Err(()));
                    return;
                }

                // A message-only window: no parent, no visible frame, and the
                // window still receives the raw input registered against it.
                let hwnd = unsafe {
                    CreateWindowExW(
                        WS_EX_TOPMOST,
                        class_name.as_ptr(),
                        std::ptr::null(),
                        WS_OVERLAPPEDWINDOW,
                        CW_USEDEFAULT,
                        CW_USEDEFAULT,
                        CW_USEDEFAULT,
                        CW_USEDEFAULT,
                        HWND_MESSAGE,
                        std::ptr::null_mut(),
                        h_instance,
                        std::ptr::null_mut(),
                    )
                };
                if hwnd == 0 {
                    unsafe { UnregisterClassW(class_name.as_ptr(), h_instance) };
                    let _ = ready_tx.send(Err(()));
                    return;
                }

                // Publish the shared state before any message can arrive.
                unsafe { set_user_data(hwnd, state_ref) };

                let device = RAWINPUTDEVICE {
                    us_usage_page: 0x01, // Generic Desktop
                    us_usage: 0x02,      // Mouse
                    dw_flags: RIDEV_INPUTSINK,
                    hwnd_target: hwnd,
                };
                let registered = unsafe {
                    RegisterRawInputDevices(&device, 1, size_of::<RAWINPUTDEVICE>() as u32)
                };
                if registered == 0 {
                    unsafe {
                        DestroyWindow(hwnd);
                        UnregisterClassW(class_name.as_ptr(), h_instance);
                    }
                    let _ = ready_tx.send(Err(()));
                    return;
                }

                if ready_tx.send(Ok(hwnd)).is_err() {
                    // The starter gave up; wind the reader down immediately.
                    unsafe {
                        DestroyWindow(hwnd);
                        UnregisterClassW(class_name.as_ptr(), h_instance);
                    }
                    return;
                }

                let mut msg: MSG = unsafe { std::mem::zeroed() };
                while unsafe { GetMessageW(&mut msg, 0 as HWND, 0, 0) } > 0 {
                    unsafe {
                        TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                }

                unsafe { UnregisterClassW(class_name.as_ptr(), h_instance) };
                // `state` (the `Box`) drops here, after the last message.
                drop(state);
            })
            .ok()?;

        let hwnd = match ready_rx.recv() {
            Ok(Ok(hwnd)) => hwnd,
            _ => {
                let _ = handle.join();
                return None;
            }
        };

        Some(RawMouse {
            dx,
            dy,
            packets,
            handle: Some(handle),
            hwnd,
        })
    }

    /// Ask the reader thread's window to quit.
    pub(super) unsafe fn post_close(hwnd: isize) {
        unsafe { PostMessageW(hwnd, WM_CLOSE, 0, 0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_mouse_totals_since_is_componentwise() {
        let earlier = MouseTotals {
            dx: 10,
            dy: -4,
            packets: 3,
        };
        let later = MouseTotals {
            dx: 25,
            dy: -40,
            packets: 9,
        };
        assert_eq!(later.since(earlier), MouseDelta { dx: 15, dy: -36 });
        // Saturating on the low side.
        let wrapped = MouseTotals {
            dx: i64::MIN,
            dy: i64::MAX,
            packets: 0,
        };
        assert_eq!(
            wrapped.since(later),
            MouseDelta {
                dx: i64::MIN,
                dy: i64::MAX.saturating_sub(-40),
            }
        );
        // Packets do not participate in the delta.
        assert_eq!(
            MouseTotals::default().since(MouseTotals::default()),
            MouseDelta::default()
        );
    }

    #[cfg(windows)]
    #[test]
    fn raw_mouse_struct_layouts_match_sdk() {
        use std::mem::{offset_of, size_of};

        // 64-bit: two DWORDs plus three pointer-sized fields. 32-bit: five
        // DWORDs. (The task brief said 24 on 64-bit; the SDK layout with
        // `wParam`/`lParam` included is 32.)
        assert_eq!(
            size_of::<imp::RAWINPUTHEADER>(),
            if cfg!(target_pointer_width = "64") {
                32
            } else {
                20
            }
        );
        // usFlags u16, two pad bytes, then the 4-aligned button union,
        // ulRawButtons, lLastX, lLastY, ulExtraInformation.
        assert_eq!(size_of::<imp::RAWMOUSE>(), 24);
        assert_eq!(offset_of!(imp::RAWMOUSE, l_last_x), 12);
        // Two USHORTs, a ULONG and an HWND.
        assert_eq!(
            size_of::<imp::RAWINPUTDEVICE>(),
            if cfg!(target_pointer_width = "64") {
                16
            } else {
                12
            }
        );
    }

    #[test]
    fn raw_mouse_starts_and_stops() {
        // The reader thread must come up and go down without hanging. On
        // non-Windows platforms `start` returns None immediately.
        let mouse = RawMouse::start();
        #[cfg(windows)]
        let mouse = mouse.expect("raw mouse reader should start on Windows");
        let before = mouse.totals();
        assert_eq!(before, MouseTotals::default());
        drop(mouse);
    }
}
