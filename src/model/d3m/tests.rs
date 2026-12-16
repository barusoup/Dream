use super::container::{Packing, Writer};
use super::*;
use crate::model::anim::{AnimClip, Channel, Interpolation, Key, Target};
use crate::model::{
    AlphaMode, Material, Mesh, Node, Skin, TexelFilter, TextureRef, UvTransform, Wrap,
};
use crate::texture::{DecodedTexture, PreparedFormat};
use glam::{Mat4, Quat, Vec3};

fn checker(size: u32, seed: u8) -> DecodedTexture {
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let on = ((x / 4) + (y / 4)) % 2 == 0;
            let v = if on { 220 } else { 40 };
            pixels.extend_from_slice(&[v, (x * 255 / size) as u8, seed, 255]);
        }
    }
    DecodedTexture::from_rgba8(pixels, size, size)
}

/// A curved grid with every attribute.
fn grid_mesh(n: u32, material: usize, node: usize, skinned: bool) -> Mesh {
    let mut mesh = Mesh {
        name: format!("grid{n}"),
        material,
        node: Some(node),
        ..Mesh::default()
    };
    for y in 0..=n {
        for x in 0..=n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            let z = (u * 3.0).sin() * 0.25;
            mesh.positions.push([u * 2.0 - 1.0, z, v * 2.0 - 1.0]);
            let normal = Vec3::new(-(u * 3.0).cos() * 0.75, 1.0, 0.0).normalize();
            mesh.normals.push(normal.to_array());
            mesh.tangents
                .push([1.0, 0.0, 0.0, if x % 2 == 0 { 1.0 } else { -1.0 }]);
            mesh.uvs.push([u, v]);
            mesh.uvs1.push([u * 0.5, v * 0.5 + 0.25]);
            if skinned {
                mesh.joints.push([0, 1, 0, 0]);
                mesh.weights.push([1.0 - u, u, 0.0, 0.0]);
            }
        }
    }
    for y in 0..n {
        for x in 0..n {
            let i = y * (n + 1) + x;
            mesh.indices
                .extend_from_slice(&[i, i + n + 1, i + 1, i + 1, i + n + 1, i + n + 2]);
        }
    }
    mesh
}

fn key(time: f32, value: [f32; 4]) -> Key {
    Key {
        time,
        value,
        in_tangent: [0.0; 4],
        out_tangent: [0.0; 4],
    }
}

fn sample_model() -> Model {
    let base = checker(64, 10);
    let normal = DecodedTexture::from_rgba8([128u8, 128, 255, 255].repeat(16 * 16), 16, 16);
    let base_map = TextureRef {
        texture: base.clone(),
        tex_coord: 0,
        transform: Some(UvTransform {
            offset: [0.25, 0.5],
            rotation: 0.3,
            scale: [2.0, 2.0],
            tex_coord: Some(1),
        }),
        wrap_s: Wrap::MirroredRepeat,
        wrap_t: Wrap::ClampToEdge,
        mag_filter: TexelFilter::Nearest,
        min_filter: TexelFilter::Linear,
    };
    let normal_map = TextureRef {
        texture: normal,
        tex_coord: 0,
        transform: None,
        wrap_s: Wrap::Repeat,
        wrap_t: Wrap::Repeat,
        mag_filter: TexelFilter::Linear,
        min_filter: TexelFilter::Linear,
    };
    let materials = vec![
        Material {
            name: "painted".into(),
            base_color: [0.9, 0.8, 0.7, 1.0],
            base_color_texture: Some(base.clone()),
            base_color_map: Some(base_map.clone()),
            normal_texture: Some(normal_map),
            normal_scale: 0.8,
            metallic_factor: 0.1,
            roughness_factor: 0.6,
            emissive_factor: [0.1, 0.2, 0.3],
            emissive_strength: 2.0,
            // The same image again in a colour role: stored once.
            emissive_texture: Some(base_map),
            alpha_mode: AlphaMode::Mask,
            alpha_cutoff: 0.3,
            double_sided: true,
            unsupported: vec!["KHR_materials_sheen".into()],
            ..Material::default()
        },
        Material {
            name: "plain".into(),
            ..Material::default()
        },
    ];
    let nodes = vec![
        Node {
            name: "root".into(),
            translation: Vec3::new(1.0, 2.0, 3.0),
            rotation: Quat::from_rotation_y(0.5),
            scale: Vec3::splat(2.0),
            children: vec![1, 2],
            mesh: Some(0),
            skin: None,
        },
        Node {
            name: "bone0".into(),
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            children: vec![],
            mesh: Some(1),
            skin: Some(0),
        },
        Node {
            name: "bone1".into(),
            translation: Vec3::X,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            children: vec![],
            mesh: None,
            skin: None,
        },
    ];
    let times = [0.0, 0.5, 1.0];
    let clips = vec![AnimClip {
        name: "wave".into(),
        duration: 1.0,
        channels: vec![
            Channel {
                node: 1,
                target: Target::Rotation,
                interpolation: Interpolation::Linear,
                keys: times
                    .iter()
                    .map(|&t| key(t, Quat::from_rotation_z(t).to_array()))
                    .collect(),
            },
            Channel {
                node: 2,
                target: Target::Translation,
                interpolation: Interpolation::Step,
                keys: times.iter().map(|&t| key(t, [t, 0.0, 0.0, 0.0])).collect(),
            },
            Channel {
                node: 0,
                target: Target::Scale,
                interpolation: Interpolation::CubicSpline,
                keys: vec![
                    Key {
                        time: 0.0,
                        in_tangent: [0.1, 0.2, 0.3, 0.0],
                        value: [1.0, 1.0, 1.0, 0.0],
                        out_tangent: [0.4, 0.5, 0.6, 0.0],
                    },
                    Key {
                        time: 1.0,
                        in_tangent: [0.7, 0.8, 0.9, 0.0],
                        value: [2.0, 2.0, 2.0, 0.0],
                        out_tangent: [1.0, 1.1, 1.2, 0.0],
                    },
                ],
            },
        ],
    }];
    Model {
        meshes: vec![grid_mesh(12, 0, 0, false), grid_mesh(6, 1, 1, true)],
        materials,
        nodes,
        skins: vec![Skin {
            joints: vec![1, 2],
            inverse_binds: vec![Mat4::IDENTITY, Mat4::from_translation(-Vec3::X)],
        }],
        clips,
        roots: vec![0],
    }
}

/// Joint indices that carry weight (the writer zeroes the rest).
fn skinning(mesh: &Mesh) -> Vec<[u16; 4]> {
    mesh.joints
        .iter()
        .zip(&mesh.weights)
        .map(|(j, w)| std::array::from_fn(|c| if w[c] > 0.0 { j[c] } else { 0 }))
        .collect()
}

fn without_textures(model: &Model) -> Model {
    let mut model = model.clone();
    for material in &mut model.materials {
        *material = Material {
            name: material.name.clone(),
            ..Material::default()
        };
    }
    model
}

#[test]
fn d3m_lossless_round_trip_is_exact() {
    let model = sample_model();
    let bytes = model.to_d3m(&WriteOptions::lossless()).expect("write");
    let loaded = Model::load_d3m(&bytes).expect("load");
    assert_eq!(loaded.meshes.len(), 2);
    for (a, b) in model.meshes.iter().zip(&loaded.meshes) {
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.normals, b.normals);
        assert_eq!(a.tangents, b.tangents);
        assert_eq!(a.uvs, b.uvs);
        assert_eq!(a.uvs1, b.uvs1);
        assert_eq!(a.weights, b.weights);
        assert_eq!(skinning(a), skinning(b));
        assert_eq!(a.indices, b.indices);
        assert_eq!((a.material, a.node, &a.name), (b.material, b.node, &b.name));
    }
    assert_eq!(loaded.roots, vec![0]);
    for (a, b) in model.nodes.iter().zip(&loaded.nodes) {
        assert_eq!(
            (&a.name, a.translation, a.scale),
            (&b.name, b.translation, b.scale)
        );
        assert!(a.rotation.abs_diff_eq(b.rotation, 1e-6));
        assert_eq!((&a.children, a.mesh, a.skin), (&b.children, b.mesh, b.skin));
    }
    assert_eq!(loaded.skins[0].joints, vec![1, 2]);
    assert_eq!(loaded.skins[0].inverse_binds, model.skins[0].inverse_binds);

    let (a, b) = (&model.materials[0], &loaded.materials[0]);
    assert_eq!(a.name, b.name);
    assert_eq!(a.base_color, b.base_color);
    assert_eq!(
        (a.metallic_factor, a.roughness_factor),
        (b.metallic_factor, b.roughness_factor)
    );
    assert_eq!(
        (a.emissive_factor, a.emissive_strength),
        (b.emissive_factor, b.emissive_strength)
    );
    assert_eq!(
        (a.alpha_mode, a.alpha_cutoff, a.double_sided),
        (b.alpha_mode, b.alpha_cutoff, b.double_sided)
    );
    assert_eq!(a.normal_scale, b.normal_scale);
    assert_eq!(a.unsupported, b.unsupported);
    let map = b.base_color_map.as_ref().expect("base map");
    assert_eq!(
        (map.wrap_s, map.wrap_t),
        (Wrap::MirroredRepeat, Wrap::ClampToEdge)
    );
    assert_eq!(
        (map.mag_filter, map.min_filter),
        (TexelFilter::Nearest, TexelFilter::Linear)
    );
    assert_eq!(map.uv_set(), 1);
    assert_eq!(map.transform.expect("transform").offset, [0.25, 0.5]);
    // RGBA8 storage: level 0 is the source, and both colour slots share one
    // prepared chain.
    assert_eq!(
        map.texture.rgba8(),
        a.base_color_texture.as_ref().unwrap().pixels.as_slice()
    );
    let emissive = b.emissive_texture.as_ref().expect("emissive");
    assert!(std::sync::Arc::ptr_eq(
        map.texture.prepared.as_ref().unwrap(),
        emissive.texture.prepared.as_ref().unwrap()
    ));
    assert!(b.base_color_texture.as_ref().unwrap().prepared.is_some());
    assert!(loaded.materials[1].base_color_map.is_none());

    let clip = &loaded.clips[0];
    assert_eq!((clip.name.as_str(), clip.duration), ("wave", 1.0));
    for (a, b) in model.clips[0].channels.iter().zip(&clip.channels) {
        assert_eq!(
            (a.node, a.target, a.interpolation),
            (b.node, b.target, b.interpolation)
        );
        for (ka, kb) in a.keys.iter().zip(&b.keys) {
            assert_eq!((ka.time, ka.value), (kb.time, kb.value));
            assert_eq!(
                (ka.in_tangent, ka.out_tangent),
                (kb.in_tangent, kb.out_tangent)
            );
        }
    }
}

#[test]
fn d3m_default_encoding_stays_within_tolerances() {
    let model = sample_model();
    let options = WriteOptions {
        optimize: false,
        ..WriteOptions::default()
    };
    // Vertex and index bytes as stored, before compression (a regular grid
    // compresses to almost nothing either way).
    let geometry = without_textures(&model);
    let mesh_bytes = |options: WriteOptions| -> u64 {
        let bytes = geometry.to_d3m(&options).expect("write");
        let container = container::Container::parse(&bytes).expect("parse");
        let manifest: manifest::Manifest =
            serde_json::from_slice(container.manifest).expect("json");
        manifest
            .meshes
            .iter()
            .flat_map(|m| {
                [
                    Some(&m.index),
                    Some(&m.position),
                    m.normal.as_ref(),
                    m.tangent.as_ref(),
                ]
                .into_iter()
                .chain([
                    m.uv0.as_ref(),
                    m.uv1.as_ref(),
                    m.joints.as_ref(),
                    m.weights.as_ref(),
                ])
                .flatten()
                .map(|a| container.entry(a.section as usize).unwrap().raw)
                .collect::<Vec<_>>()
            })
            .sum()
    };
    let lossless = mesh_bytes(WriteOptions::lossless());
    let quantized = mesh_bytes(options.clone());
    // 24 instead of 56 bytes per vertex; the u16 indices are the same.
    assert!(quantized * 100 < lossless * 55, "{quantized} vs {lossless}");
    let bytes = model.to_d3m(&options).expect("write");
    let loaded = Model::load_d3m(&bytes).expect("load");
    for (a, b) in model.meshes.iter().zip(&loaded.meshes) {
        assert_eq!(a.indices, b.indices);
        for (p, q) in a.positions.iter().zip(&b.positions) {
            let error = Vec3::from(*p).distance(Vec3::from(*q));
            assert!(
                error <= options.position_tolerance * 1.8,
                "position error {error}"
            );
        }
        for (n, m) in a.normals.iter().zip(&b.normals) {
            let angle = super::quantize::tests::angle_degrees(*n, *m);
            assert!(angle < 0.01, "normal error {angle} degrees");
        }
        for (t, u) in a.tangents.iter().zip(&b.tangents) {
            let angle =
                super::quantize::tests::angle_degrees([t[0], t[1], t[2]], [u[0], u[1], u[2]]);
            assert!(angle < 0.01, "tangent error {angle} degrees");
            assert_eq!(t[3], u[3]);
        }
        for (uv, vu) in a.uvs.iter().zip(&b.uvs).chain(a.uvs1.iter().zip(&b.uvs1)) {
            let error = (uv[0] - vu[0]).abs().max((uv[1] - vu[1]).abs());
            assert!(error <= options.uv_tolerance * 1.01, "uv error {error}");
        }
        assert_eq!(skinning(a), skinning(b));
        for (w, v) in a.weights.iter().zip(&b.weights) {
            assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            for c in 0..4 {
                assert!((w[c] - v[c]).abs() < 2e-5);
            }
        }
    }
    let texture = loaded.materials[0].base_color_texture.as_ref().unwrap();
    let prepared = texture.prepared.as_ref().expect("prepared");
    assert_eq!(prepared.format(), PreparedFormat::Bc7);
    assert_eq!(prepared.level_count(), 7);
    assert!(texture.pixels.is_empty(), "BC7 textures keep no RGBA8 copy");
}

#[test]
fn d3m_optimized_meshes_keep_their_triangles() {
    let model = sample_model();
    let bytes = model.to_d3m(&WriteOptions::default()).expect("write");
    let loaded = Model::load_d3m(&bytes).expect("load");
    let triangles = |mesh: &Mesh| {
        let mut tris: Vec<[[i64; 3]; 3]> = mesh
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let corner =
                    |i: u32| mesh.positions[i as usize].map(|c| (c * 1000.0).round() as i64);
                let mut tri = [corner(t[0]), corner(t[1]), corner(t[2])];
                // Same winding, canonical start.
                let start = (0..3).min_by_key(|&k| tri[k]).unwrap();
                tri.rotate_left(start);
                tri
            })
            .collect();
        tris.sort_unstable();
        tris
    };
    for (a, b) in model.meshes.iter().zip(&loaded.meshes) {
        assert_eq!(triangles(a), triangles(b));
    }
}

#[test]
fn d3m_png_textures_round_trip_losslessly() {
    let model = sample_model();
    let options = WriteOptions {
        textures: TextureEncoding::Png,
        ..WriteOptions::default()
    };
    let loaded = Model::load_d3m(&model.to_d3m(&options).expect("write")).expect("load");
    let texture = loaded.materials[0].base_color_texture.as_ref().unwrap();
    let prepared = texture.prepared.as_ref().expect("chain built at load");
    assert_eq!(
        (prepared.format(), prepared.level_count()),
        (PreparedFormat::Rgba8, 7)
    );
    assert_eq!(
        texture.rgba8(),
        model.materials[0]
            .base_color_texture
            .as_ref()
            .unwrap()
            .pixels
            .as_slice()
    );
}

#[test]
fn d3m_rewriting_a_loaded_file_reuses_its_texture_chains() {
    let model = sample_model();
    let first = model.to_d3m(&WriteOptions::default()).expect("write");
    let loaded = Model::load_d3m(&first).expect("load");
    let second = loaded.to_d3m(&WriteOptions::default()).expect("rewrite");
    let again = Model::load_d3m(&second).expect("reload");
    let chain = |m: &Model| {
        m.materials[0]
            .base_color_texture
            .as_ref()
            .unwrap()
            .prepared
            .as_ref()
            .unwrap()
            .data()
            .to_vec()
    };
    assert_eq!(
        chain(&loaded),
        chain(&again),
        "BC7 chains are copied, not re-encoded"
    );
}

#[test]
fn d3m_rejects_corruption_without_panicking() {
    let model = sample_model();
    let bytes = model.to_d3m(&WriteOptions::default()).expect("write");
    assert!(Model::load_d3m(&bytes).is_ok());
    assert!(Model::load_d3m(&[]).is_err());
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(Model::load_d3m(&bad_magic).unwrap_err().contains("magic"));
    for len in (0..bytes.len()).step_by(97) {
        assert!(
            Model::load_d3m(&bytes[..len]).is_err(),
            "truncated to {len}"
        );
    }
    // Every byte is covered by a length, the manifest CRC or a section CRC,
    // or is alignment padding the loader never reads.
    let mut seed = 0x1234_5678u32;
    for _ in 0..6000 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Half the flips land in the header, table and manifest, where a
        // flip can survive as a different (lying) value.
        let span = if seed & 1 == 0 {
            bytes.len()
        } else {
            2048.min(bytes.len())
        };
        let at = (seed as usize >> 4) % span;
        let mut flipped = bytes.clone();
        flipped[at] ^= 1 << (seed % 8);
        let _ = Model::load_d3m(&flipped);
    }
    let mut payload = bytes.clone();
    let last = payload.len() - 1;
    payload[last] ^= 0xff;
    assert!(Model::load_d3m(&payload).unwrap_err().contains("checksum"));
}

/// A container with a hand-written manifest and the given sections.
fn handmade(manifest: &str, sections: Vec<Vec<u8>>) -> Vec<u8> {
    let mut writer = Writer::default();
    for section in sections {
        writer.add(section, Packing::PLAIN);
    }
    writer.finish(manifest.as_bytes()).expect("finish")
}

const TRIANGLE: &str = r#"{"materials":[{}],"nodes":[{"mesh":0}],"meshes":[{"material":0,"node":0,
    "vertices":3,"indices":3,"index":{"section":0,"format":"u16"},
    "position":{"section":1,"format":"f32x3"}}]}"#;

fn triangle_sections(last_index: u16) -> Vec<Vec<u8>> {
    let indices = [0u16, 1, last_index]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let positions = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    vec![indices, positions]
}

#[test]
fn d3m_validates_manifest_references() {
    let model = Model::load_d3m(&handmade(TRIANGLE, triangle_sections(2))).expect("valid");
    assert_eq!(model.meshes[0].indices, vec![0, 1, 2]);
    assert_eq!(model.roots, vec![0]);

    let error = Model::load_d3m(&handmade(TRIANGLE, triangle_sections(3))).unwrap_err();
    assert!(error.contains("outside"), "{error}");

    let unknown = TRIANGLE.replacen("{\"materials\"", "{\"lights\":[],\"materials\"", 1);
    let error = Model::load_d3m(&handmade(&unknown, triangle_sections(2))).unwrap_err();
    assert!(error.contains("manifest"), "{error}");

    let cycle = TRIANGLE.replace(
        r#""nodes":[{"mesh":0}]"#,
        r#""nodes":[{"mesh":0,"children":[1]},{"children":[1]}]"#,
    );
    let error = Model::load_d3m(&handmade(&cycle, triangle_sections(2))).unwrap_err();
    assert!(
        error.contains("parent") || error.contains("cycle"),
        "{error}"
    );

    let missing_material = TRIANGLE.replace(r#""material":0"#, r#""material":4"#);
    assert!(Model::load_d3m(&handmade(&missing_material, triangle_sections(2))).is_err());

    let wrong_size = TRIANGLE.replace(r#""vertices":3"#, r#""vertices":4"#);
    let error = Model::load_d3m(&handmade(&wrong_size, triangle_sections(2))).unwrap_err();
    assert!(error.contains("expected"), "{error}");

    let nan = {
        let mut sections = triangle_sections(2);
        sections[1][0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        sections
    };
    assert!(Model::load_d3m(&handmade(TRIANGLE, nan)).is_err());
}

#[test]
fn d3m_shares_equal_key_times() {
    let model = sample_model();
    let bytes = model.to_d3m(&WriteOptions::default()).expect("write");
    let container = container::Container::parse(&bytes).expect("parse");
    let manifest: manifest::Manifest = serde_json::from_slice(container.manifest).expect("json");
    let channels = &manifest.clips[0].channels;
    // Rotation and translation share times [0, 0.5, 1]; the cubic channel
    // has its own.
    assert_eq!(channels[0].times, channels[1].times);
    assert_ne!(channels[0].times, channels[2].times);
}

#[test]
fn d3m_writer_rejects_inconsistent_meshes() {
    let mut model = sample_model();
    model.meshes[0].normals.pop();
    assert!(
        model
            .to_d3m(&WriteOptions::default())
            .unwrap_err()
            .contains("length")
    );
    let mut model = sample_model();
    model.meshes[0].indices[0] = 100_000;
    assert!(model.to_d3m(&WriteOptions::default()).is_err());
}

#[test]
fn d3m_zstd_sections_round_trip_and_reject_bad_frames() {
    let raw: Vec<u8> = (0..2048u32)
        .flat_map(|i| ((i as u16).wrapping_mul(37)).to_le_bytes())
        .collect();
    let mut writer = Writer::default();
    writer.add(raw.clone(), Packing::filtered(2, 2, true));
    let file = writer.finish(b"{}").expect("finish");
    let container = container::Container::parse(&file).expect("parse");
    let entry = *container.entry(0).expect("entry");
    assert_eq!(entry.codec, container::CODEC_ZSTD);
    assert_eq!((entry.lane, entry.stride), (2, 2));
    assert_eq!(container.section(0, raw.len()).unwrap().as_ref(), raw);
    // The streaming/lazy element path yields the same bytes.
    let section = container.decode(0, raw.len()).expect("decode");
    let mut streamed = Vec::new();
    section.for_each_chunk(2, |chunk| streamed.extend_from_slice(chunk));
    assert_eq!(streamed, raw);

    // A hostile stride that does not match the requested chunk size streams
    // through the bounded chunk accumulator without losing or reordering bytes.
    let mut wide = vec![0u8; 4096];
    for e in 0..1024usize {
        wide[e * 4..e * 4 + 4].copy_from_slice(&(e as u32).to_le_bytes());
    }
    let mut writer = Writer::default();
    writer.add(wide.clone(), Packing::filtered(4, 4, true));
    let wide_file = writer.finish(b"{}").expect("finish");
    let wide_container = container::Container::parse(&wide_file).expect("parse");
    let wide_entry = *wide_container.entry(0).expect("entry");
    assert_eq!(wide_entry.codec, container::CODEC_ZSTD);
    assert_eq!((wide_entry.lane, wide_entry.stride), (4, 4));
    let section = wide_container.decode(0, wide.len()).expect("decode");
    let mut streamed = Vec::new();
    section.for_each_chunk(2, |chunk| streamed.extend_from_slice(chunk));
    assert_eq!(streamed, wide);

    // A valid CRC around a corrupt Zstandard frame still fails cleanly.
    let offset = entry.offset as usize;
    let mut corrupt = file.clone();
    corrupt[offset] ^= 0xff;
    let crc = crc32fast::hash(&corrupt[offset..offset + entry.stored as usize]);
    corrupt[32 + 4..32 + 8].copy_from_slice(&crc.to_le_bytes());
    let container = container::Container::parse(&corrupt).expect("parse");
    let error = container.section(0, raw.len()).unwrap_err();
    assert!(
        error.contains("zstd") || error.contains("decompress"),
        "{error}"
    );

    // A lying decoded length is rejected before allocating.
    let mut liar = file.clone();
    liar[32 + 24..32 + 32].copy_from_slice(&(1u64 << 40).to_le_bytes());
    let error = match container::Container::parse(&liar) {
        Ok(_) => panic!("oversized section claim parsed"),
        Err(error) => error,
    };
    assert!(error.contains("invalid length"), "{error}");

    // Codec 1 (legacy DEFLATE) is not part of this single-version format.
    let mut deflate = file.clone();
    deflate[32] = 1;
    let error = match container::Container::parse(&deflate) {
        Ok(_) => panic!("unknown codec parsed"),
        Err(error) => error,
    };
    assert!(error.contains("unknown codec"), "{error}");
}

#[test]
fn d3m_rejects_filtered_texture_sections() {
    let manifest = r#"{"textures":[{"width":4,"height":4,"levels":1,
        "format":"rgba8","usage":"color","section":0}],
        "materials":[{"base_color_texture":{"texture":0}}]}"#;
    let mut writer = Writer::default();
    writer.add(vec![0; 64], Packing::filtered(4, 4, true));
    let file = writer.finish(manifest.as_bytes()).expect("finish");
    let container = container::Container::parse(&file).expect("parse");
    let entry = *container.entry(0).expect("entry");
    assert_eq!((entry.lane, entry.stride), (4, 4));
    let error = Model::load_d3m(&file).unwrap_err();
    assert!(error.contains("filtered"), "{error}");
}

#[test]
fn d3m_texture_dedup_is_exact_and_role_sensitive() {
    let model = sample_model();
    let bytes = model.to_d3m(&WriteOptions::default()).expect("write");
    let container = container::Container::parse(&bytes).expect("parse");
    let manifest: manifest::Manifest = serde_json::from_slice(container.manifest).expect("json");
    // Base colour and emissive share one image; the normal map is separate.
    assert_eq!(manifest.textures.len(), 2);

    let mut altered = model.clone();
    let mut changed = altered.materials[0].base_color_map.clone().unwrap();
    changed.texture.pixels[0] ^= 1;
    altered.materials[0].emissive_texture = Some(changed);
    let bytes = altered.to_d3m(&WriteOptions::default()).expect("write");
    let container = container::Container::parse(&bytes).expect("parse");
    let manifest: manifest::Manifest = serde_json::from_slice(container.manifest).expect("json");
    assert_eq!(manifest.textures.len(), 3, "one changed byte is distinct");

    let mut data_role = model.clone();
    let base = data_role.materials[0].base_color_map.clone().unwrap();
    data_role.materials[0].occlusion_texture = Some(base);
    let bytes = data_role.to_d3m(&WriteOptions::default()).expect("write");
    let container = container::Container::parse(&bytes).expect("parse");
    let manifest: manifest::Manifest = serde_json::from_slice(container.manifest).expect("json");
    assert_eq!(manifest.textures.len(), 3, "roles use different mip chains");
}

#[test]
fn d3m_writer_checks_prepared_textures() {
    let mut model = sample_model();
    let reference = model.materials[0].base_color_map.as_mut().unwrap();
    let prepared =
        crate::texture::PreparedTexture::new(PreparedFormat::Rgba8, 2, 2, 1, vec![0; 16])
            .expect("prepared");
    reference.texture.prepared = Some(std::sync::Arc::new(prepared));
    reference.texture.pixels.clear();
    reference.texture.width = 1;
    let error = model.to_d3m(&WriteOptions::default()).unwrap_err();
    assert!(error.contains("prepared"), "{error}");
}

#[test]
fn d3m_rejects_oversized_model_budget() {
    let manifest = r#"{"materials":[{}],"meshes":[{"material":0,"vertices":67108864,
        "indices":6,"index":{"section":0,"format":"u16"},
        "position":{"section":0,"format":"f32x3"},
        "normal":{"section":0,"format":"f32x3"},
        "tangent":{"section":0,"format":"f32x4"},
        "uv0":{"section":0,"format":"f32x2"},
        "uv1":{"section":0,"format":"f32x2"},
        "joints":{"section":0,"format":"u16x4"},
        "weights":{"section":0,"format":"f32x4"}}]}"#;
    let error = Model::load_d3m(&handmade(manifest, vec![vec![0; 4]])).unwrap_err();
    assert!(error.contains("decoded-size limit"), "{error}");
}

/// Lying manifests with valid checksums: every number in the manifest is
/// in turn replaced by edge values. Loading must fail cleanly or succeed,
/// never panic.
#[test]
fn d3m_survives_lying_manifests() {
    let model = sample_model();
    let bytes = model.to_d3m(&WriteOptions::default()).expect("write");
    let container = container::Container::parse(&bytes).expect("parse");
    let sections: Vec<Vec<u8>> = (0..)
        .map_while(|i| container.entry(i).map(|e| (i, e.raw as usize)))
        .map(|(i, raw)| container.section(i, raw).expect("section"))
        .collect();
    let manifest: serde_json::Value = serde_json::from_slice(container.manifest).expect("json");

    fn numbers(value: &serde_json::Value, path: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
        match value {
            serde_json::Value::Number(_) => out.push(path.clone()),
            serde_json::Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    path.push(i.to_string());
                    numbers(item, path, out);
                    path.pop();
                }
            }
            serde_json::Value::Object(map) => {
                for (key, item) in map {
                    path.push(key.clone());
                    numbers(item, path, out);
                    path.pop();
                }
            }
            _ => {}
        }
    }
    let mut paths = Vec::new();
    numbers(&manifest, &mut Vec::new(), &mut paths);
    assert!(paths.len() > 100, "{}", paths.len());
    let edges = [
        serde_json::json!(0),
        serde_json::json!(1),
        serde_json::json!(3),
        serde_json::json!(4_294_967_295u64),
        serde_json::json!(-1),
        serde_json::json!(1e30),
    ];
    let mut loaded_ok = 0;
    for path in &paths {
        for edge in &edges {
            let mut lie = manifest.clone();
            let mut slot = &mut lie;
            for key in path {
                slot = match slot {
                    serde_json::Value::Array(items) => &mut items[key.parse::<usize>().unwrap()],
                    serde_json::Value::Object(map) => map.get_mut(key).unwrap(),
                    _ => unreachable!(),
                };
            }
            *slot = edge.clone();
            let text = serde_json::to_string(&lie).unwrap();
            let file = handmade(&text, sections.clone());
            if Model::load_d3m(&file).is_ok() {
                loaded_ok += 1;
            }
        }
    }
    // Plenty of edits are harmless (a factor of 0, a time of 1), most are not.
    assert!(loaded_ok > 0 && loaded_ok < paths.len() * edges.len());
}
