//! `dream_agent`: Rust tooling for agents working on Dream.
//!
//! - `verify [--full]`: changed-file verification (or the full gate).
//! - `frames`: frame stats, pair diffs, sequence flicker metrics and gates.
//!
//! Commands are non-interactive, print compact results and support `--json`.
//! Logs go under `target/agent/logs/`.

use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const HELP: &str = "\
dream_agent - Rust tooling for agents working on Dream

Usage:
  dream_agent verify [--full] [--json]
      Changed-file verification: rustfmt check, cargo check and targeted
      module/example/test checks from git changes. --full runs fmt, check,
      all tests, doc tests and cargo doc.

  dream_agent frames stats <image> [--json]
  dream_agent frames diff <a> <b> [--threshold N] [--out diff.png] [--json]
  dream_agent frames sequence <dir | files...> [--mask sky|all] [--json]
      [--threshold N] [--max-changed N] [--max-osc PCT]

  dream_agent help
";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        None | Some("help") | Some("-h") | Some("--help") => {
            print!("{HELP}");
            Ok(true)
        }
        Some("verify") => verify(&args[1..]),
        Some("frames") => frames(&args[1..]),
        Some(other) => Err(format!(
            "unknown command '{other}' (try `dream_agent help`)"
        )),
    };
    match result {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(error) => {
            eprintln!("dream_agent: {error}");
            std::process::exit(1);
        }
    }
}

// ---------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn flag_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn positionals(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut skip = false;
    for arg in args {
        if skip {
            skip = false;
            continue;
        }
        if matches!(
            arg.as_str(),
            "--mask" | "--threshold" | "--max-changed" | "--max-osc" | "--out"
        ) {
            skip = true;
            continue;
        }
        if arg == "--json" || arg == "-h" || arg == "--help" {
            continue;
        }
        if !arg.starts_with('-') {
            out.push(arg.clone());
        }
    }
    out
}

fn validate_frames_args(
    args: &[String],
    value_flags: &[&str],
    bool_flags: &[&str],
) -> Result<usize, String> {
    let mut i = 0usize;
    let mut positionals = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if bool_flags.contains(&arg) {
            i += 1;
            continue;
        }
        if value_flags.contains(&arg) {
            if i + 1 >= args.len() || args[i + 1].starts_with("--") {
                return Err(format!("option {arg} needs a value"));
            }
            i += 2;
            continue;
        }
        if arg.starts_with('-') {
            return Err(format!("unknown option '{arg}'"));
        }
        positionals += 1;
        i += 1;
    }
    Ok(positionals)
}

struct FrameImage {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

fn load_image(path: &Path) -> Result<FrameImage, String> {
    let decoded = image::open(path)
        .map_err(|e| format!("cannot read image {}: {e}", path.display()))?
        .to_rgb8();
    Ok(FrameImage {
        width: decoded.width(),
        height: decoded.height(),
        rgb: decoded.into_raw(),
    })
}

fn is_sky(rgb: &[u8], at: usize) -> bool {
    let (r, g, b) = (rgb[at] as i32, rgb[at + 1] as i32, rgb[at + 2] as i32);
    b > r + 35 && b > 170 && g > r && g < b
}

fn mask_name(mask: &str) -> Result<bool, String> {
    match mask {
        "all" => Ok(false),
        "sky" | "blue" => Ok(true),
        other => Err(format!("unknown mask '{other}' (use all or sky)")),
    }
}

struct Bounds {
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
    any: bool,
}

impl Bounds {
    fn new() -> Self {
        Self {
            min_x: u32::MAX,
            min_y: u32::MAX,
            max_x: 0,
            max_y: 0,
            any: false,
        }
    }
    fn add(&mut self, x: u32, y: u32) {
        self.any = true;
        self.min_x = self.min_x.min(x);
        self.min_y = self.min_y.min(y);
        self.max_x = self.max_x.max(x);
        self.max_y = self.max_y.max(y);
    }
    fn json(&self) -> Value {
        if self.any {
            json!([self.min_x, self.min_y, self.max_x, self.max_y])
        } else {
            Value::Null
        }
    }
}

fn frames(args: &[String]) -> Result<bool, String> {
    let Some(command) = args.first().map(String::as_str) else {
        return Err("frames needs a subcommand: stats, diff or sequence".into());
    };
    let rest = &args[1..];
    match command {
        "stats" => frames_stats(rest),
        "diff" => frames_diff(rest),
        "sequence" | "seq" => frames_sequence(rest),
        "help" | "-h" | "--help" => {
            print!("{HELP}");
            Ok(true)
        }
        other => Err(format!("unknown frames subcommand '{other}'")),
    }
}

fn frames_stats(args: &[String]) -> Result<bool, String> {
    let count = validate_frames_args(args, &[], &["--json"])?;
    if count != 1 {
        return Err("frames stats needs exactly one image path".into());
    }
    let paths = positionals(args);
    let Some(path) = paths.first() else {
        return Err("frames stats needs an image path".into());
    };
    let img = load_image(Path::new(path))?;
    let pixels = (img.width as usize) * (img.height as usize);
    let mut sum = [0f64; 3];
    let mut sky = 0usize;
    for i in 0..pixels {
        for k in 0..3 {
            sum[k] += f64::from(img.rgb[i * 3 + k]);
        }
        if is_sky(&img.rgb, i * 3) {
            sky += 1;
        }
    }
    let mean = sum.map(|s| s / pixels.max(1) as f64);
    let luma = 0.2126 * mean[0] + 0.7152 * mean[1] + 0.0722 * mean[2];
    if flag(args, "--json") {
        println!(
            "{}",
            json!({
                "path": path,
                "width": img.width,
                "height": img.height,
                "mean_rgb": mean,
                "mean_luma": luma,
                "sky_pixels": sky,
                "sky_percent": 100.0 * sky as f64 / pixels.max(1) as f64,
            })
        );
    } else {
        println!(
            "{path}: {}x{} mean_rgb=({:.1},{:.1},{:.1}) luma={:.1} sky={:.2}%",
            img.width,
            img.height,
            mean[0],
            mean[1],
            mean[2],
            luma,
            100.0 * sky as f64 / pixels.max(1) as f64
        );
    }
    Ok(true)
}

fn frames_diff(args: &[String]) -> Result<bool, String> {
    let count = validate_frames_args(args, &["--threshold", "--out"], &["--json"])?;
    if count != 2 {
        return Err("frames diff needs exactly two image paths".into());
    }
    let paths = positionals(args);
    if paths.len() < 2 {
        return Err("frames diff needs two image paths".into());
    }
    let threshold: u8 = flag_value(args, "--threshold")
        .map(|v| v.parse::<u8>().map_err(|e| e.to_string()))
        .transpose()?
        .unwrap_or(0);
    let a = load_image(Path::new(&paths[0]))?;
    let b = load_image(Path::new(&paths[1]))?;
    if (a.width, a.height) != (b.width, b.height) {
        return Err(format!(
            "image sizes differ: {}x{} vs {}x{}",
            a.width, a.height, b.width, b.height
        ));
    }
    let pixels = (a.width as usize) * (a.height as usize);
    let mut changed = 0usize;
    let mut sum = 0u64;
    let mut max_diff = 0u8;
    let mut bounds = Bounds::new();
    let mut diff_pixels = vec![0u8; pixels * 3];
    for y in 0..a.height {
        for x in 0..a.width {
            let i = (y * a.width + x) as usize;
            let mut worst = 0u8;
            for k in 0..3 {
                let d = a.rgb[i * 3 + k].abs_diff(b.rgb[i * 3 + k]);
                sum += u64::from(d);
                worst = worst.max(d);
                diff_pixels[i * 3 + k] = d.saturating_mul(8);
            }
            max_diff = max_diff.max(worst);
            if worst > threshold {
                changed += 1;
                bounds.add(x, y);
            }
        }
    }
    if let Some(out) = flag_value(args, "--out") {
        let img = image::RgbImage::from_raw(a.width, a.height, diff_pixels)
            .ok_or_else(|| "diff image buffer".to_string())?;
        img.save(&out)
            .map_err(|e| format!("cannot write diff image {out}: {e}"))?;
    }
    let mean = sum as f64 / (pixels * 3).max(1) as f64;
    let percent = 100.0 * changed as f64 / pixels.max(1) as f64;
    if flag(args, "--json") {
        println!(
            "{}",
            json!({
                "a": paths[0],
                "b": paths[1],
                "width": a.width,
                "height": a.height,
                "threshold": threshold,
                "changed_pixels": changed,
                "changed_percent": percent,
                "mean_abs_diff": mean,
                "max_channel_diff": max_diff,
                "bbox": bounds.json(),
            })
        );
    } else {
        println!(
            "changed={changed} ({percent:.2}%) mean_abs_diff={mean:.3} max_diff={max_diff} bbox={}",
            bounds.json()
        );
    }
    Ok(true)
}

fn collect_sequence(inputs: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut paths = Vec::new();
    for input in inputs {
        let path = Path::new(input);
        if path.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
                .map_err(|e| format!("cannot read directory {}: {e}", path.display()))?
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                            matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg")
                        })
                })
                .collect();
            entries.sort();
            paths.extend(entries);
        } else {
            paths.push(path.to_path_buf());
        }
    }
    Ok(paths)
}

fn frames_sequence(args: &[String]) -> Result<bool, String> {
    let count = validate_frames_args(
        args,
        &["--mask", "--threshold", "--max-changed", "--max-osc"],
        &["--json"],
    )?;
    if count == 0 {
        return Err("frames sequence needs a directory or frame paths".into());
    }
    let inputs = positionals(args);
    if inputs.is_empty() {
        return Err("frames sequence needs a directory or frame paths".into());
    }
    let paths = collect_sequence(&inputs)?;
    if paths.len() < 2 {
        return Err(format!(
            "frames sequence needs at least 2 frames (found {})",
            paths.len()
        ));
    }
    let mask_arg = flag_value(args, "--mask").unwrap_or_else(|| "sky".to_string());
    let sky_mask = mask_name(&mask_arg)?;
    let threshold: u8 = flag_value(args, "--threshold")
        .map(|v| v.parse::<u8>().map_err(|e| e.to_string()))
        .transpose()?
        .unwrap_or(0);
    let images: Vec<FrameImage> = paths
        .iter()
        .map(|p| load_image(p))
        .collect::<Result<Vec<_>, _>>()?;
    let (width, height) = (images[0].width, images[0].height);
    for (path, img) in paths.iter().zip(&images) {
        if (img.width, img.height) != (width, height) {
            return Err(format!("frame size mismatch at {}", path.display()));
        }
    }
    let pixels = (width as usize) * (height as usize);
    let mut mask_bits = vec![!sky_mask; pixels];
    if sky_mask {
        for (i, on) in mask_bits.iter_mut().enumerate() {
            *on = is_sky(&images[0].rgb, i * 3);
        }
    }
    let mask_count = mask_bits.iter().filter(|v| **v).count();
    let frame_count = images.len();
    let mut changed_per_frame = Vec::with_capacity(frame_count - 1);
    let mut diff_per_frame = Vec::with_capacity(frame_count - 1);
    let mut luma_sum = vec![0f64; pixels];
    let mut luma_sq = vec![0f64; pixels];
    let mut last_sign = vec![0i8; pixels];
    let mut flips = vec![0u32; pixels];
    let mut changed_bounds = Bounds::new();
    let mut osc_bounds = Bounds::new();
    for img in &images {
        for i in 0..pixels {
            let l = (0.2126 * f64::from(img.rgb[i * 3])
                + 0.7152 * f64::from(img.rgb[i * 3 + 1])
                + 0.0722 * f64::from(img.rgb[i * 3 + 2]))
                / 255.0;
            luma_sum[i] += l;
            luma_sq[i] += l * l;
        }
    }
    for t in 1..frame_count {
        let prev = &images[t - 1].rgb;
        let cur = &images[t].rgb;
        let mut changed = 0usize;
        let mut sum = 0u64;
        for y in 0..height {
            for x in 0..width {
                let i = (y * width + x) as usize;
                let (dr, dg, db) = (
                    prev[i * 3].abs_diff(cur[i * 3]),
                    prev[i * 3 + 1].abs_diff(cur[i * 3 + 1]),
                    prev[i * 3 + 2].abs_diff(cur[i * 3 + 2]),
                );
                let worst = dr.max(dg).max(db);
                sum += u64::from(dr) + u64::from(dg) + u64::from(db);
                if mask_bits[i] && worst > threshold {
                    changed += 1;
                    changed_bounds.add(x, y);
                }
                if mask_bits[i] {
                    let dl = i32::from(cur[i * 3 + 1]) - i32::from(prev[i * 3 + 1])
                        + i32::from(cur[i * 3 + 2])
                        - i32::from(prev[i * 3 + 2]);
                    if dl != 0 {
                        let sign = if dl > 0 { 1 } else { -1 };
                        if last_sign[i] != 0 && sign != last_sign[i] {
                            flips[i] += 1;
                        }
                        last_sign[i] = sign;
                    }
                }
            }
        }
        changed_per_frame.push(changed);
        diff_per_frame.push(sum as f64 / (pixels * 3).max(1) as f64);
    }
    let mut oscillating = 0usize;
    let mut luma_var_sum = 0f64;
    for y in 0..height {
        for x in 0..width {
            let i = (y * width + x) as usize;
            if !mask_bits[i] {
                continue;
            }
            let mean = luma_sum[i] / frame_count as f64;
            luma_var_sum += (luma_sq[i] / frame_count as f64 - mean * mean)
                .max(0.0)
                .sqrt();
            if flips[i] >= 2 {
                oscillating += 1;
                osc_bounds.add(x, y);
            }
        }
    }
    let changed_mean = changed_per_frame.iter().sum::<usize>() as f64 / (frame_count - 1) as f64;
    let changed_max = changed_per_frame.iter().copied().max().unwrap_or(0);
    let diff_mean = diff_per_frame.iter().sum::<f64>() / (frame_count - 1) as f64;
    let changed_pct = 100.0 * changed_mean / mask_count.max(1) as f64;
    let osc_pct = 100.0 * oscillating as f64 / mask_count.max(1) as f64;
    let luma_std = luma_var_sum / mask_count.max(1) as f64;
    let mut failures = Vec::new();
    if let Some(limit) = flag_value(args, "--max-changed")
        .map(|v| v.parse::<f64>().map_err(|e| e.to_string()))
        .transpose()?
        && changed_mean > limit
    {
        failures.push(format!("changed pixels/frame {changed_mean:.1} > {limit}"));
    }
    if let Some(limit) = flag_value(args, "--max-osc")
        .map(|v| v.parse::<f64>().map_err(|e| e.to_string()))
        .transpose()?
        && osc_pct > limit
    {
        failures.push(format!("oscillating sky {osc_pct:.2}% > {limit}%"));
    }
    let ok = failures.is_empty();
    if flag(args, "--json") {
        println!(
            "{}",
            json!({
                "ok": ok,
                "frames": frame_count,
                "width": width,
                "height": height,
                "mask": if sky_mask { "sky" } else { "all" },
                "mask_pixels": mask_count,
                "changed_pixels_mean": changed_mean,
                "changed_pixels_max": changed_max,
                "changed_percent_mean": changed_pct,
                "mean_abs_diff": diff_mean,
                "oscillating_pixels": oscillating,
                "oscillating_percent": osc_pct,
                "mean_luma_std": luma_std,
                "changed_bbox": changed_bounds.json(),
                "oscillating_bbox": osc_bounds.json(),
                "failures": failures,
            })
        );
    } else {
        println!(
            "frames={frame_count} {width}x{height} mask={} px={mask_count} changed/frame={changed_mean:.1} ({changed_pct:.2}%) mean_abs_diff={diff_mean:.3} osc>=2={oscillating} ({osc_pct:.2}%) luma_std={luma_std:.3}",
            if sky_mask { "sky" } else { "all" }
        );
        for failure in &failures {
            println!("FAIL {failure}");
        }
        println!("{}", if ok { "PASS" } else { "FAIL" });
    }
    Ok(ok)
}

// ---------------------------------------------------------------------------
// Verify
// ---------------------------------------------------------------------------

struct Step {
    name: String,
    ok: bool,
    ms: u128,
    log: String,
    tail: String,
}

fn changed_files() -> Result<Vec<String>, String> {
    let output = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .map_err(|e| format!("run git status: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "git status failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let mut files = Vec::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if line.len() < 4 {
            continue;
        }
        let path = line[3..].trim();
        let path = path.rsplit(" -> ").next().unwrap_or(path);
        let path = path.trim_matches('"').replace('\\', "/");
        if path != ".freebuff" && !path.starts_with(".freebuff/") {
            files.push(path);
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for next in chars.by_ref() {
                if next.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn tail(text: &str, lines: usize) -> String {
    let clean = strip_ansi(text);
    let all: Vec<&str> = clean.lines().collect();
    let start = all.len().saturating_sub(lines);
    all[start..].join("\n")
}

fn run_step(root: &Path, name: &str, program: &str, args: &[String]) -> Step {
    let started = Instant::now();
    let tmp = root.join("target/agent/tmp");
    let _ = std::fs::create_dir_all(&tmp);
    let output = Command::new(program)
        .args(args)
        .current_dir(root)
        .env("TEMP", &tmp)
        .env("TMP", &tmp)
        .env("TMPDIR", &tmp)
        .output();
    let ms = started.elapsed().as_millis();
    let log_path = root
        .join("target/agent/logs")
        .join(format!("{}.log", name.replace(['/', ' ', ':'], "_")));
    let (ok, combined) = match output {
        Ok(out) => {
            let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
            if !out.stderr.is_empty() {
                if !text.is_empty() && !text.ends_with('\n') {
                    text.push('\n');
                }
                text.push_str(&String::from_utf8_lossy(&out.stderr));
            }
            (out.status.success(), text)
        }
        Err(error) => (false, format!("cannot run {program}: {error}")),
    };
    if let Some(parent) = log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(&log_path, &combined);
    Step {
        name: name.to_string(),
        ok,
        ms,
        log: log_path.to_string_lossy().replace('\\', "/"),
        tail: if ok {
            String::new()
        } else {
            tail(&combined, 60)
        },
    }
}

fn verify(args: &[String]) -> Result<bool, String> {
    if flag(args, "--help") || flag(args, "-h") {
        print!("{HELP}");
        return Ok(true);
    }
    for arg in args {
        if !matches!(arg.as_str(), "--full" | "--json") {
            return Err(format!("unknown verify option '{arg}'"));
        }
    }
    let full = flag(args, "--full");
    let json_out = flag(args, "--json");
    let root = std::env::current_dir().map_err(|e| format!("current directory: {e}"))?;
    let changed = if full { Vec::new() } else { changed_files()? };
    let mut steps = Vec::new();
    if full {
        let c = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        steps.push(run_step(
            &root,
            "fmt",
            "cargo",
            &c(&["fmt", "--all", "--", "--check"]),
        ));
        steps.push(run_step(
            &root,
            "check",
            "cargo",
            &c(&["check", "--all-targets"]),
        ));
        steps.push(run_step(
            &root,
            "test",
            "cargo",
            &c(&["test", "--all-targets"]),
        ));
        steps.push(run_step(&root, "doc-test", "cargo", &c(&["test", "--doc"])));
        steps.push(run_step(
            &root,
            "doc",
            "cargo",
            &c(&["doc", "--no-deps", "--lib"]),
        ));
    } else if !changed.is_empty() {
        let rust_changed: Vec<&String> = changed
            .iter()
            .filter(|p| p.ends_with(".rs") && root.join(p).is_file())
            .collect();
        if !rust_changed.is_empty() {
            let mut fmt_args: Vec<String> = vec![
                "--edition".into(),
                "2024".into(),
                "--check".into(),
                "--config".into(),
                "skip_children=true".into(),
            ];
            fmt_args.extend(rust_changed.iter().map(|p| (*p).clone()));
            steps.push(run_step(&root, "rustfmt", "rustfmt", &fmt_args));
        }
        let needs_cargo = changed.iter().any(|p| {
            p.ends_with(".rs")
                || p.ends_with(".wgsl")
                || p == "Cargo.toml"
                || p == "Cargo.lock"
                || p == "build.rs"
        });
        if needs_cargo {
            steps.push(run_step(
                &root,
                "check-all",
                "cargo",
                &["check".into(), "--all-targets".into()],
            ));
            let mut filters = BTreeSet::new();
            let mut bin_checks = BTreeSet::new();
            let mut example_checks = BTreeSet::new();
            let mut test_checks = BTreeSet::new();
            for path in &changed {
                if let Some(rest) = path.strip_prefix("src/") {
                    if let Some(module) = rest.strip_suffix(".rs") {
                        if let Some(bin) = module.strip_prefix("bin/") {
                            bin_checks.insert(bin.to_string());
                        } else if module != "lib" && module != "main" {
                            let clean = module.strip_suffix("/mod").unwrap_or(module);
                            if !clean.is_empty() {
                                let filter = clean.replace('/', "::");
                                if filter != "lib" && filter != "main" {
                                    filters.insert(filter);
                                }
                            }
                        }
                    }
                } else if let Some(rest) = path.strip_prefix("examples/") {
                    if let Some(name) = rest.strip_suffix(".rs") {
                        example_checks.insert(name.to_string());
                    }
                } else if let Some(rest) = path.strip_prefix("tests/") {
                    if let Some(name) = rest.strip_suffix(".rs") {
                        if name != "common" && !name.contains('/') {
                            test_checks.insert(name.to_string());
                        }
                    }
                }
            }
            for bin in bin_checks {
                steps.push(run_step(
                    &root,
                    &format!("check-bin-{bin}"),
                    "cargo",
                    &["check".into(), "--bin".into(), bin],
                ));
            }
            for example in example_checks {
                steps.push(run_step(
                    &root,
                    &format!("check-example-{example}"),
                    "cargo",
                    &["check".into(), "--example".into(), example],
                ));
            }
            for test in test_checks {
                steps.push(run_step(
                    &root,
                    &format!("test-{test}"),
                    "cargo",
                    &["test".into(), "--test".into(), test],
                ));
            }
            for filter in filters.into_iter().take(4) {
                steps.push(run_step(
                    &root,
                    &format!("test-lib-{}", filter.replace("::", "-")),
                    "cargo",
                    &["test".into(), "--lib".into(), filter],
                ));
            }
        }
    } else {
        println!("no changed files; use `dream_agent verify --full` for the full gate");
        return Ok(true);
    }
    let ok = steps.iter().all(|s| s.ok);
    if json_out {
        let list: Vec<Value> = steps
            .iter()
            .map(|s| {
                json!({
                    "name": s.name,
                    "ok": s.ok,
                    "ms": s.ms,
                    "log": s.log,
                    "tail": s.tail,
                })
            })
            .collect();
        println!(
            "{}",
            json!({
                "ok": ok,
                "mode": if full { "full" } else { "changed" },
                "changed": changed,
                "steps": list,
            })
        );
    } else {
        for step in &steps {
            println!(
                "{} {:<26} {:>6} ms  {}",
                if step.ok { "PASS" } else { "FAIL" },
                step.name,
                step.ms,
                step.log
            );
            if !step.ok && !step.tail.is_empty() {
                println!("{}", step.tail);
            }
        }
        if steps.is_empty() {
            println!(
                "no Rust or shader targets affected by {} changed file(s)",
                changed.len()
            );
        }
        println!("{}", if ok { "PASS" } else { "FAIL" });
    }
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_options() {
        assert!(frames(&["sequence".into(), "frames".into(), "--bogus".into()]).is_err());
        assert!(verify(&["--bogus".into()]).is_err());
        assert!(frames(&["stats".into(), "--json".into(), "a".into(), "b".into()]).is_err());
    }
}
