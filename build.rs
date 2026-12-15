fn fnv1a_64_normalized(bytes: &[u8]) -> (u64, usize) {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut len = 0usize;
    for &b in bytes {
        if b == b'\r' {
            continue;
        }
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        len += 1;
    }
    (hash, len)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Track directory membership as well as current shader files so newly
    // added WGSL passes are validated on the next build.
    println!("cargo:rerun-if-changed=src");
    let mut failed = false;
    let entries = wgsl_files("src");

    assert!(
        !entries.is_empty(),
        "no .wgsl files found in src/; build validation skipped?"
    );
    // FSR 3.1 pass files are concatenated after the shared prelude at load, so
    // validate them the same way here.
    let prelude = std::fs::read_to_string("src/fsr3_common.wgsl").unwrap_or_default();
    // PBR shaders get the shared lighting module prepended at load; validate
    // them the same way here.
    let lighting = std::fs::read_to_string("src/lighting/lighting.wgsl").unwrap_or_default();
    // `crate::lighting::SHADER` is lighting.wgsl + the stub; the RT variant
    // swaps the stub for the ray-query file. Both are precompiled below where
    // a consumer shader calls `lighting_eval`.
    let lighting_stub =
        std::fs::read_to_string("src/lighting/lighting_stub.wgsl").unwrap_or_default();
    let lighting_rt = std::fs::read_to_string("src/lighting/lighting_rt.wgsl").unwrap_or_default();
    let lighting_full = format!("{lighting}{lighting_stub}");
    let lighting_rt_full = format!("{lighting}{lighting_rt}");
    let lighting_full_norm = lighting_full.replace("\r\n", "\n");
    let lighting_rt_norm = lighting_rt_full.replace("\r\n", "\n");
    // Atmosphere and fog passes (`atmo_*`, `fog_*`) each get their family's
    // common maths prepended, at load and here.
    let atmo_common = std::fs::read_to_string("src/gfx/atmo_common.wgsl").unwrap_or_default();
    let fog_common = std::fs::read_to_string("src/gfx/fog_common.wgsl").unwrap_or_default();
    // Cloud passes (`cloud_*`) get the atmosphere and cloud maths; the sky
    // environment map also composites the cloud panorama, so it takes them too.
    let cloud_common = std::fs::read_to_string("src/gfx/cloud_common.wgsl").unwrap_or_default();
    // The layer-marching passes (panorama march, view march, shadow map)
    // also take the layer maths, which read their `cp` uniform.
    let cloud_layers = std::fs::read_to_string("src/gfx/cloud_layers.wgsl").unwrap_or_default();
    let spv_options = naga::back::spv::Options {
        flags: naga::back::spv::Options::default()
            .flags
            .difference(naga::back::spv::WriterFlags::DEBUG),
        ..naga::back::spv::Options::default()
    };
    let mut compiled_entries: Vec<(u64, usize, Vec<u32>)> = Vec::new();
    let mut seen_keys = std::collections::HashSet::new();

    for path in entries {
        println!("cargo:rerun-if-changed={}", path.display());
        let raw_source = std::fs::read_to_string(&path).expect("read wgsl");
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let prelude_only = name == "fsr3_common.wgsl"
            || name == "lighting.wgsl"
            || name == "lighting_stub.wgsl"
            || name == "lighting_rt.wgsl";
        let mut variants = Vec::new();
        for (p_pre, l_pre, src_var) in [
            (
                prelude.as_str(),
                lighting_full.as_str(),
                raw_source.as_str(),
            ),
            (
                &prelude.replace(
                    "

", "
",
                ),
                &lighting_full_norm,
                &raw_source.replace(
                    "

", "
",
                ),
            ),
        ] {
            let mut s = src_var.to_string();
            if name.starts_with("fsr3_") && name != "fsr3_common.wgsl" {
                s = format!(
                    "{p_pre}
{s}"
                );
            }
            if name.starts_with("atmo_") && name != "atmo_common.wgsl" {
                s = format!(
                    "{atmo_common}
{s}"
                );
            }
            // The reference path tracer's primary sky is the sky pass's sky,
            // so it takes the atmosphere maths the same way.
            if name == "pt_reference.wgsl" {
                s = format!(
                    "{atmo_common}
{s}"
                );
            }
            if name.starts_with("fog_") && name != "fog_common.wgsl" {
                s = format!(
                    "{fog_common}
{s}"
                );
            }
            if matches!(
                name.as_str(),
                "cloud_march.wgsl" | "cloud_view_march.wgsl" | "cloud_shadow.wgsl"
            ) {
                s = format!(
                    "{atmo_common}
{cloud_common}
{cloud_layers}
{s}"
                );
            } else if name.starts_with("cloud_")
                && name != "cloud_common.wgsl"
                && name != "cloud_layers.wgsl"
            {
                s = format!(
                    "{atmo_common}
{cloud_common}
{s}"
                );
            }
            // The cloud march core uses the atmosphere's types and transmittance.
            if name == "cloud_common.wgsl" {
                s = format!(
                    "{atmo_common}
{s}"
                );
            }
            if name == "atmo_envmap.wgsl" {
                s = format!(
                    "{cloud_common}
{s}"
                );
            }
            if s.contains("lighting_eval") && name != "lighting.wgsl" {
                // Runtime callers concatenate `crate::lighting::SHADER` with no separator.
                s = format!("{l_pre}{s}");
            }
            variants.push(s);
        }
        // The lighting fragments only validate as part of a consumer shader
        // (lighting.wgsl calls the trace function the stub/RT file defines).
        // The cloud layer maths read a `cp` uniform only its passes declare.
        if name == "lighting.wgsl"
            || name == "lighting_stub.wgsl"
            || name == "lighting_rt.wgsl"
            || name == "cloud_layers.wgsl"
        {
            continue;
        }
        let source = &variants[0];
        let module = match naga::front::wgsl::parse_str(source) {
            Ok(module) => module,
            Err(error) => {
                eprintln!(
                    "WGSL parse error in {}:\n{}",
                    path.display(),
                    error.emit_to_string(source)
                );
                failed = true;
                continue;
            }
        };
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        let info = match validator.validate(&module) {
            Ok(info) => info,
            Err(error) => {
                eprintln!("WGSL validation error in {}:\n{error:?}", path.display());
                failed = true;
                continue;
            }
        };
        if prelude_only {
            continue;
        }
        match naga::back::spv::write_vec(&module, &info, &spv_options, None) {
            Ok(words) => {
                for variant in &variants {
                    let (h, len) = fnv1a_64_normalized(variant.as_bytes());
                    if seen_keys.insert((h, len)) {
                        compiled_entries.push((h, len, words.clone()));
                    }
                }
            }
            Err(error) => {
                eprintln!("SPIR-V generation failed for {}: {error:?}", path.display());
                failed = true;
            }
        }
        // The RT lighting variant of a consumer shader: same source with the
        // stub swapped for the ray-query file, precompiled under its own key.
        if raw_source.contains("lighting_eval") && !prelude_only {
            let rt_variants: Vec<String> = variants
                .iter()
                .map(|variant| {
                    if let Some(stripped) = variant.strip_prefix(lighting_full.as_str()) {
                        format!("{lighting_rt_full}{stripped}")
                    } else if let Some(stripped) = variant.strip_prefix(lighting_full_norm.as_str())
                    {
                        format!("{lighting_rt_norm}{stripped}")
                    } else {
                        variant.clone()
                    }
                })
                .collect();
            let rt_source = &rt_variants[0];
            let rt_module = match naga::front::wgsl::parse_str(rt_source) {
                Ok(module) => module,
                Err(error) => {
                    eprintln!(
                        "WGSL parse error in RT variant of {}:\n{}",
                        path.display(),
                        error.emit_to_string(rt_source)
                    );
                    failed = true;
                    continue;
                }
            };
            let mut rt_validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            let rt_info = match rt_validator.validate(&rt_module) {
                Ok(info) => info,
                Err(error) => {
                    eprintln!(
                        "WGSL validation error in RT variant of {}:\n{error:?}",
                        path.display()
                    );
                    failed = true;
                    continue;
                }
            };
            match naga::back::spv::write_vec(&rt_module, &rt_info, &spv_options, None) {
                Ok(words) => {
                    for variant in &rt_variants {
                        let (h, len) = fnv1a_64_normalized(variant.as_bytes());
                        if seen_keys.insert((h, len)) {
                            compiled_entries.push((h, len, words.clone()));
                        }
                    }
                }
                Err(error) => {
                    eprintln!(
                        "SPIR-V generation failed for RT variant of {}: {error:?}",
                        path.display()
                    );
                    failed = true;
                }
            }
        }
    }
    if failed {
        panic!("one or more WGSL shaders failed; see errors above");
    }

    if let Ok(out_dir) = std::env::var("OUT_DIR") {
        let dest = std::path::Path::new(&out_dir).join("precompiled_shaders.rs");
        let mut code = String::from(
            "pub static PRECOMPILED_SPV: &[(u64, usize, &[u32])] = &[
",
        );
        for (hash, len, words) in &compiled_entries {
            code.push_str(&format!("    ({hash:#018x}, {len}, &["));
            for w in words {
                code.push_str(&format!("{w:#010x},"));
            }
            code.push_str(
                "]),
",
            );
        }
        code.push_str(
            "];
",
        );
        let _ = std::fs::write(dest, code);
    }
}

/// Every .wgsl under `root`, recursively (submodules keep their shaders
/// beside their code).
fn wgsl_files(root: &str) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut dirs = vec![std::path::PathBuf::from(root)];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("read source dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "wgsl") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}
