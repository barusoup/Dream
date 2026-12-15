//! Convert glTF/GLB (or `.d3m`) models to `.d3m`, and measure the result.
//!
//! ```text
//! cargo run --release --bin d3m_convert -- input.glb [output.d3m] [options]
//!   --textures bc7|rgba8|png   texture storage (default bc7)
//!   --lossless                 f32 attributes, RGBA8 textures, original order
//!   --no-quantize | --no-optimize | --no-compress
//!   --position-tolerance M     largest position error in model units (0.0002)
//!   --name NAME                model name stored in the file
//!   --bench N                  time N loads of the input and of the output
//! ```
//!
//! Without an output path the file is encoded in memory and only measured.

use dream::model::Model;
use dream::model::d3m::{TextureEncoding, WriteOptions};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() {
    if let Err(error) = run() {
        eprintln!("d3m_convert: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut options = WriteOptions::default();
    let mut bench = 0usize;
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--textures" => {
                options.textures = match value("--textures")?.as_str() {
                    "bc7" => TextureEncoding::Bc7,
                    "rgba8" => TextureEncoding::Rgba8,
                    "png" => TextureEncoding::Png,
                    other => return Err(format!("unknown texture encoding '{other}'")),
                }
            }
            "--lossless" => {
                options = WriteOptions {
                    name: options.name.clone(),
                    ..WriteOptions::lossless()
                }
            }
            "--no-quantize" => options.quantize = false,
            "--no-optimize" => options.optimize = false,
            "--no-compress" => options.compress = false,
            "--position-tolerance" => {
                options.position_tolerance = value("--position-tolerance")?
                    .parse()
                    .map_err(|_| "--position-tolerance needs a number")?
            }
            "--name" => options.name = value("--name")?,
            "--bench" => {
                bench = value("--bench")?
                    .parse()
                    .map_err(|_| "--bench needs a count")?
            }
            "-h" | "--help" => {
                println!(
                    "usage: d3m_convert input.(glb|gltf|d3m) [output.d3m] [options]; see the source header"
                );
                return Ok(());
            }
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}")),
            _ if input.is_none() => input = Some(arg.into()),
            _ if output.is_none() => output = Some(arg.into()),
            _ => return Err(format!("unexpected argument {arg}")),
        }
    }
    let input = input.ok_or("no input file (try --help)")?;
    if options.name.is_empty() {
        options.name = input
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
    }

    let input_bytes = std::fs::read(&input)
        .map_err(|error| format!("cannot read {}: {error}", input.display()))?;
    let load_input = |bytes: &[u8]| -> Result<std::sync::Arc<Model>, String> {
        if is_d3m(&input) {
            Model::load_d3m(bytes)
        } else if input
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gltf"))
        {
            // External buffers and images resolve relative to the file.
            Model::load_gltf_file(&input)
        } else {
            Model::load_gltf(bytes)
        }
    };
    let started = Instant::now();
    let model = load_input(&input_bytes)?;
    let load_time = started.elapsed();
    let started = Instant::now();
    let encoded = model.to_d3m(&options)?;
    let encode_time = started.elapsed();
    let decoded = Model::load_d3m(&encoded)?;

    println!("{}", input.display());
    println!("  {}", model.summary());
    println!(
        "  input   {:>10}  loaded in {:>8.2} ms, {} in memory",
        size(input_bytes.len()),
        load_time.as_secs_f64() * 1e3,
        size(memory(&model))
    );
    println!(
        "  d3m     {:>10}  encoded in {:>7.0} ms, {} in memory",
        size(encoded.len()),
        encode_time.as_secs_f64() * 1e3,
        size(memory(&decoded))
    );
    report_error(&model, &options)?;

    if bench > 0 {
        let input_ms = median_ms(bench, || load_input(&input_bytes).map(drop))?;
        let d3m_ms = median_ms(bench, || Model::load_d3m(&encoded).map(drop))?;
        println!(
            "  load    input {input_ms:.2} ms, d3m {d3m_ms:.2} ms (median of {bench}; {:.1}x)",
            input_ms / d3m_ms
        );
    }

    if let Some(output) = output {
        std::fs::write(&output, &encoded)
            .map_err(|error| format!("cannot write {}: {error}", output.display()))?;
        println!("  wrote {}", output.display());
    }
    Ok(())
}

fn is_d3m(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("d3m"))
}

fn median_ms(runs: usize, mut f: impl FnMut() -> Result<(), String>) -> Result<f64, String> {
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let started = Instant::now();
        f()?;
        times.push(started.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}

/// CPU bytes the loaded model holds: vertex arrays, indices and texture
/// data (each shared texture once).
fn memory(model: &Model) -> usize {
    let mut total = 0;
    for mesh in &model.meshes {
        total += mesh.positions.len() * 12
            + mesh.normals.len() * 12
            + mesh.uvs.len() * 8
            + mesh.uvs1.len() * 8
            + mesh.tangents.len() * 16
            + mesh.joints.len() * 8
            + mesh.weights.len() * 16
            + mesh.indices.len() * 4;
    }
    let mut seen = std::collections::HashSet::new();
    for material in &model.materials {
        let maps = [
            material.base_color_map.as_ref(),
            material.metallic_roughness_texture.as_ref(),
            material.normal_texture.as_ref(),
            material.occlusion_texture.as_ref(),
            material.emissive_texture.as_ref(),
        ];
        let textures = material
            .base_color_texture
            .iter()
            .chain(maps.into_iter().flatten().map(|m| &m.texture));
        for texture in textures {
            let key = match &texture.prepared {
                Some(prepared) => std::sync::Arc::as_ptr(prepared) as usize,
                None => texture.pixels.as_ptr() as usize,
            };
            if seen.insert(key) {
                total += texture.cpu_bytes();
            }
        }
    }
    total
}

/// Largest attribute errors the encoding makes. Measured on an encode with
/// the same quantisation but no reordering (and no textures, for speed), so
/// vertices pair up by index.
fn report_error(source: &Model, options: &WriteOptions) -> Result<(), String> {
    let mut geometry = source.clone();
    for material in &mut geometry.materials {
        *material = dream::model::Material::default();
    }
    let unordered = WriteOptions {
        optimize: false,
        compress: false,
        ..options.clone()
    };
    let decoded = Model::load_d3m(&geometry.to_d3m(&unordered)?)?;
    let (mut position, mut normal, mut tangent, mut uv, mut extent) =
        (0.0f32, 0.0f64, 0.0f64, 0.0f32, 0.0f32);
    let angle = |a: &[f32], b: &[f32]| {
        let a = [a[0], a[1], a[2]].map(f64::from);
        let b = [b[0], b[1], b[2]].map(f64::from);
        let cross = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let sin = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        sin.atan2(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
            .to_degrees()
            * f64::from(u8::from(len > 0.5))
    };
    for (a, b) in source.meshes.iter().zip(&decoded.meshes) {
        for (p, q) in a.positions.iter().zip(&b.positions) {
            for c in 0..3 {
                position = position.max((p[c] - q[c]).abs());
                extent = extent.max(p[c].abs());
            }
        }
        for (n, m) in a.normals.iter().zip(&b.normals) {
            normal = normal.max(angle(n, m));
        }
        for (t, u) in a.tangents.iter().zip(&b.tangents) {
            tangent = tangent.max(angle(t, u));
        }
        for (s, t) in a.uvs.iter().zip(&b.uvs).chain(a.uvs1.iter().zip(&b.uvs1)) {
            uv = uv.max((s[0] - t[0]).abs().max((s[1] - t[1]).abs()));
        }
    }
    println!(
        "  error   position {:.4} mm (extent {extent:.2}), normal {normal:.4} deg, tangent {tangent:.4} deg, uv {uv:.2e}",
        position * 1e3,
    );
    Ok(())
}

fn size(bytes: usize) -> String {
    if bytes >= 1 << 20 {
        format!("{:.2} MiB", bytes as f64 / (1 << 20) as f64)
    } else {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    }
}
