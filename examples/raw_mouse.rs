#![cfg_attr(windows, windows_subsystem = "windows")]

//! Prints the raw mouse totals every 100 ms for five seconds. No window is
//! needed: the reader runs on its own thread.
//!
//! ```text
//! cargo run --release --example raw_mouse
//! ```
//!
//! Move the mouse while it runs; `dx`/`dy` are raw counts (positive right and
//! down) and `packets` counts the relative-move packets seen. On an
//! automated session with no real mouse, the totals stay zero and the example
//! still starts and exits cleanly.

use std::time::{Duration, Instant};

use dream::latency::RawMouse;

fn main() {
    let Some(mouse) = RawMouse::start() else {
        eprintln!("raw mouse input unavailable on this platform");
        return;
    };

    let start = Instant::now();
    let tick = Duration::from_millis(100);
    while start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(tick);
        let totals = mouse.totals();
        println!(
            "t={:>4.1}s  dx={:<8} dy={:<8} packets={}",
            start.elapsed().as_secs_f32(),
            totals.dx,
            totals.dy,
            totals.packets,
        );
    }

    println!("done");
    drop(mouse);
}
