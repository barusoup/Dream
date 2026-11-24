//! Choosing where exported sprites go.
//!
//! Export uses the platform's native folder picker, so the user never has to
//! type a path and the chosen folder is a real, writable location. The path
//! field on the Assets page remains editable for people who prefer to paste
//! one. This module is deliberately small and isolated: it is the app's only
//! Win32 shell call.

use std::path::PathBuf;

/// The folder the Assets page starts on: `Pictures\Dream Sprites` when it
/// exists, then `Documents\Dream Sprites`, then a local `exports` folder.
pub fn default_export_folder() -> PathBuf {
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let home = PathBuf::from(home);
        let pictures = home.join("Pictures").join("Dream Sprites");
        if home.join("Pictures").is_dir() {
            return pictures;
        }
        let documents = home.join("Documents").join("Dream Sprites");
        if home.join("Documents").is_dir() {
            return documents;
        }
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("exports")
}

/// Show the system folder chooser. `None` means the user cancelled, or the
/// platform has no picker wired up (the text field still works everywhere).
#[cfg(windows)]
pub fn pick_folder(title: &str) -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use std::ptr;

    #[repr(C)]
    struct BrowseInfoW {
        hwnd_owner: *mut core::ffi::c_void,
        pidl_root: *mut core::ffi::c_void,
        display_name: *mut u16,
        title: *const u16,
        flags: u32,
        callback:
            Option<unsafe extern "system" fn(*mut core::ffi::c_void, u32, isize, isize) -> i32>,
        callback_param: isize,
        image: i32,
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn SHBrowseForFolderW(info: *const BrowseInfoW) -> *mut core::ffi::c_void;
        fn SHGetPathFromIDListW(pidl: *const core::ffi::c_void, path: *mut u16) -> i32;
    }
    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoTaskMemFree(block: *mut core::ffi::c_void);
        fn CoInitializeEx(reserved: *mut core::ffi::c_void, coinit: u32) -> i32;
        fn CoUninitialize();
    }

    const MAX_PATH: usize = 260;
    const BIF_RETURNONLYFSDIRS: u32 = 0x0001;
    const BIF_EDITBOX: u32 = 0x0010;
    const BIF_NEWDIALOGSTYLE: u32 = 0x0040;
    const COINIT_APARTMENTTHREADED: u32 = 0x2;

    let mut title: Vec<u16> = title.encode_utf16().collect();
    title.push(0);
    let mut display = [0u16; MAX_PATH];
    let mut flags = BIF_RETURNONLYFSDIRS | BIF_EDITBOX | BIF_NEWDIALOGSTYLE;
    // SAFETY: `info` points at a live local struct whose title and display
    // buffers outlive the modal call. `BIF_NEWDIALOGSTYLE` requires COM on
    // the calling thread; every successful CoInitializeEx (S_OK or S_FALSE)
    // is paired with CoUninitialize below. The returned PIDL is owned by the
    // shell allocator and is freed exactly once with `CoTaskMemFree`.
    unsafe {
        /// `RPC_E_CHANGED_MODE`: the thread already has COM in another
        /// apartment. The shell can still show the dialog; we just must not
        /// uninitialize an apartment we did not initialize.
        const RPC_E_CHANGED_MODE: i32 = 0x8001_0106u32 as i32;
        let hr = CoInitializeEx(ptr::null_mut(), COINIT_APARTMENTTHREADED);
        let balance = hr >= 0;
        if !balance && hr != RPC_E_CHANGED_MODE {
            // No shell apartment available: use the classic dialog, which
            // does not depend on one.
            flags &= !BIF_NEWDIALOGSTYLE;
        }
        let info = BrowseInfoW {
            hwnd_owner: ptr::null_mut(),
            pidl_root: ptr::null_mut(),
            display_name: display.as_mut_ptr(),
            title: title.as_ptr(),
            flags,
            callback: None,
            callback_param: 0,
            image: 0,
        };
        let pidl = SHBrowseForFolderW(&info);
        if pidl.is_null() {
            if balance {
                CoUninitialize();
            }
            return None;
        }
        let mut path = [0u16; MAX_PATH];
        let ok = SHGetPathFromIDListW(pidl, path.as_mut_ptr());
        CoTaskMemFree(pidl);
        if balance {
            CoUninitialize();
        }
        if ok == 0 {
            return None;
        }
        let len = path.iter().position(|&unit| unit == 0).unwrap_or(MAX_PATH);
        Some(PathBuf::from(OsString::from_wide(&path[..len])))
    }
}

#[cfg(not(windows))]
pub fn pick_folder(_title: &str) -> Option<PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_export_folder_is_a_dream_sprites_directory_or_local_exports() {
        let folder = default_export_folder();
        let text = folder.to_string_lossy();
        assert!(
            text.ends_with("Dream Sprites") || text.ends_with("exports"),
            "unexpected default export folder: {text}"
        );
    }
}
