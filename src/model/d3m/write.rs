//! `.d3m` writing: deduplicate and encode textures, optimise and quantise
//! meshes in parallel, then pack every section.

use super::container::{Packing, Writer};
use super::manifest::{
    MAttr, MChannel, MClip, MMaterial, MMesh, MNode, MSkin, MTexRef, MTexture, MTransform, Manifest,
};
use super::optimize::{vertex_cache, vertex_fetch};
use super::quantize::{bounds, oct_encode, unorm16_encode, unorm16_error, weights_encode};
use super::{MAX_VERTICES, TextureEncoding, WriteOptions, par_map};
use crate::model::anim::{Interpolation, Target};
use crate::model::{AlphaMode, Mesh, Model, TexelFilter, TextureRef, Wrap};
use crate::texture::{DecodedTexture, PrepareOptions, PreparedFormat, PreparedTexture};
use glam::Mat4;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

/// What a texture holds, which decides how its mips are built.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Role {
    Color,
    Normal,
    Data,
}

pub(super) fn write<'m>(model: &'m Model, options: &WriteOptions) -> Result<Vec<u8>, String> {
    validate(model)?;
    let mut writer = Writer::default();

    // Textures, deduplicated by content and role.
    let mut texture_index: HashMap<(u64, Role), usize> = HashMap::new();
    let mut texture_jobs: Vec<(&'m DecodedTexture, Role)> = Vec::new();
    let mut materials = Vec::with_capacity(model.materials.len());
    for material in &model.materials {
        let mut slot = |texture: Option<&'m DecodedTexture>,
                        reference: Option<&TextureRef>,
                        role: Role|
         -> Result<Option<MTexRef>, String> {
            let Some(texture) = texture else {
                return Ok(None);
            };
            let key = (texture_key(texture)?, role);
            let next = texture_jobs.len();
            let index = *texture_index.entry(key).or_insert(next);
            if index == next {
                texture_jobs.push((texture, role));
            }
            Ok(Some(tex_ref(index, reference)))
        };
        let refd = |r: &'m Option<TextureRef>| (r.as_ref().map(|r| &r.texture), r.as_ref());
        let base = match &material.base_color_map {
            Some(map) => (Some(&map.texture), Some(map)),
            None => (material.base_color_texture.as_ref(), None),
        };
        let base_color_texture = slot(base.0, base.1, Role::Color)?;
        let (t, r) = refd(&material.metallic_roughness_texture);
        let metallic_roughness_texture = slot(t, r, Role::Data)?;
        let (t, r) = refd(&material.normal_texture);
        let normal_texture = slot(t, r, Role::Normal)?;
        let (t, r) = refd(&material.occlusion_texture);
        let occlusion_texture = slot(t, r, Role::Data)?;
        let (t, r) = refd(&material.emissive_texture);
        let emissive_texture = slot(t, r, Role::Color)?;
        materials.push(MMaterial {
            name: material.name.clone(),
            base_color: material.base_color,
            metallic: material.metallic_factor,
            roughness: material.roughness_factor,
            emissive: material.emissive_factor,
            emissive_strength: material.emissive_strength,
            double_sided: material.double_sided,
            alpha_mode: match material.alpha_mode {
                AlphaMode::Opaque => "opaque",
                AlphaMode::Mask => "mask",
                AlphaMode::Blend => "blend",
            }
            .into(),
            alpha_cutoff: material.alpha_cutoff,
            normal_scale: material.normal_scale,
            occlusion_strength: material.occlusion_strength,
            base_color_texture,
            metallic_roughness_texture,
            normal_texture,
            occlusion_texture,
            emissive_texture,
            unsupported: material.unsupported.clone(),
        });
    }
    // BC7 encoding is parallel inside each texture; run textures one by one.
    let mut textures = Vec::with_capacity(texture_jobs.len());
    for (texture, role) in &texture_jobs {
        let (meta, bytes) = encode_texture(texture, *role, options.textures)?;
        let section = writer.add(
            bytes,
            Packing::filtered(0, 0, options.compress && meta.0 != "png"),
        );
        textures.push(MTexture {
            width: texture.width,
            height: texture.height,
            levels: meta.1,
            format: meta.0.into(),
            usage: match role {
                Role::Color => "color",
                Role::Normal => "normal",
                Role::Data => "data",
            }
            .into(),
            section,
        });
    }

    // Meshes in parallel; sections are numbered afterwards in mesh order.
    let encoded = par_map(&model.meshes, |mesh| Ok(encode_mesh(mesh, options)))?;
    let mut meshes = Vec::with_capacity(encoded.len());
    for (mut manifest_mesh, sections) in encoded {
        let base = writer.len();
        for (bytes, packing) in sections {
            writer.add(bytes, packing);
        }
        for attr in attrs_mut(&mut manifest_mesh) {
            attr.section += base;
        }
        meshes.push(manifest_mesh);
    }

    let nodes = model
        .nodes
        .iter()
        .map(|node| MNode {
            name: node.name.clone(),
            translation: node.translation.to_array(),
            rotation: node.rotation.to_array(),
            scale: node.scale.to_array(),
            children: node.children.clone(),
            mesh: node.mesh,
            skin: node.skin,
        })
        .collect();

    let skins = model
        .skins
        .iter()
        .map(|skin| {
            let identity = skin.inverse_binds.iter().all(|m| *m == Mat4::IDENTITY);
            let inverse_binds = (!identity).then(|| {
                let floats: Vec<f32> = skin
                    .inverse_binds
                    .iter()
                    .flat_map(|m| m.to_cols_array())
                    .collect();
                writer.add(
                    f32_bytes(&floats),
                    Packing::filtered(0, 0, options.compress),
                )
            });
            MSkin {
                joints: skin.joints.clone(),
                inverse_binds,
            }
        })
        .collect();

    let mut times_sections: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut clips = Vec::with_capacity(model.clips.len());
    for clip in &model.clips {
        let mut channels = Vec::with_capacity(clip.channels.len());
        for channel in &clip.channels {
            if channel.keys.is_empty() {
                continue;
            }
            let times: Vec<f32> = channel.keys.iter().map(|k| k.time).collect();
            let bits: Vec<u32> = times.iter().map(|t| t.to_bits()).collect();
            let times_section = match times_sections.get(&bits) {
                Some(&section) => section,
                None => {
                    let section =
                        writer.add(f32_bytes(&times), Packing::filtered(4, 4, options.compress));
                    times_sections.insert(bits, section);
                    section
                }
            };
            let comps = if channel.target == Target::Rotation {
                4
            } else {
                3
            };
            let cubic = channel.interpolation == Interpolation::CubicSpline;
            let mut values =
                Vec::with_capacity(channel.keys.len() * comps * if cubic { 3 } else { 1 });
            for key in &channel.keys {
                if cubic {
                    values.extend_from_slice(&key.in_tangent[..comps]);
                    values.extend_from_slice(&key.value[..comps]);
                    values.extend_from_slice(&key.out_tangent[..comps]);
                } else {
                    values.extend_from_slice(&key.value[..comps]);
                }
            }
            let stride = comps * 4 * if cubic { 3 } else { 1 };
            let values_section = writer.add(
                f32_bytes(&values),
                Packing::filtered(4, stride, options.compress),
            );
            channels.push(MChannel {
                node: channel.node,
                target: match channel.target {
                    Target::Translation => "translation",
                    Target::Rotation => "rotation",
                    Target::Scale => "scale",
                }
                .into(),
                interpolation: match channel.interpolation {
                    Interpolation::Step => "step",
                    Interpolation::Linear => "linear",
                    Interpolation::CubicSpline => "cubic",
                }
                .into(),
                keys: channel.keys.len(),
                times: times_section,
                values: values_section,
            });
        }
        let last_key = clip
            .channels
            .iter()
            .filter_map(|c| c.keys.last().map(|k| k.time))
            .fold(0.0f32, f32::max);
        clips.push(MClip {
            name: clip.name.clone(),
            duration: clip.duration.max(last_key),
            channels,
        });
    }

    let manifest = Manifest {
        name: options.name.clone(),
        generator: format!("dream {}", env!("CARGO_PKG_VERSION")),
        textures,
        materials,
        meshes,
        nodes,
        skins,
        clips,
    };
    let json = serde_json::to_vec(&manifest).map_err(|error| format!("d3m: manifest: {error}"))?;
    Ok(writer.finish(&json))
}

/// Reject models the format (or the loader's validation) cannot hold.
fn validate(model: &Model) -> Result<(), String> {
    for (index, mesh) in model.meshes.iter().enumerate() {
        let n = mesh.positions.len();
        let bad = |what: &str| Err(format!("d3m: mesh {index} {what}"));
        if n == 0 || n > MAX_VERTICES {
            return bad("has no vertices or too many");
        }
        if mesh.indices.is_empty() || mesh.indices.len() % 3 != 0 {
            return bad("needs a whole number of triangles");
        }
        if mesh.indices.iter().any(|&i| i as usize >= n) {
            return bad("has an index outside its vertices");
        }
        let lengths = [
            mesh.normals.len(),
            mesh.uvs.len(),
            mesh.uvs1.len(),
            mesh.tangents.len(),
            mesh.joints.len(),
            mesh.weights.len(),
        ];
        if lengths.iter().any(|&len| len != 0 && len != n) {
            return bad("has an attribute whose length differs from its positions");
        }
        if mesh.joints.is_empty() != mesh.weights.is_empty() {
            return bad("needs both joints and weights");
        }
        if mesh.material >= model.materials.len() {
            return bad("names a missing material");
        }
        if mesh.node.is_some_and(|node| node >= model.nodes.len()) {
            return bad("names a missing node");
        }
    }
    Ok(())
}

/// Content hash of an image (prepared chains hash their encoded bytes).
fn texture_key(texture: &DecodedTexture) -> Result<u64, String> {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (texture.width, texture.height).hash(&mut hasher);
    match &texture.prepared {
        Some(prepared) => {
            (1u8, prepared.format(), prepared.level_count()).hash(&mut hasher);
            prepared.data().hash(&mut hasher);
        }
        None => {
            if texture.pixels.len() != texture.width as usize * texture.height as usize * 4
                || texture.width == 0
                || texture.height == 0
            {
                return Err(format!(
                    "d3m: texture {}x{} has {} bytes of pixels",
                    texture.width,
                    texture.height,
                    texture.pixels.len()
                ));
            }
            0u8.hash(&mut hasher);
            texture.pixels.hash(&mut hasher);
        }
    }
    Ok(hasher.finish())
}

/// A texture reference; `None` (a bare base colour texture) takes the
/// defaults: UV set 0, repeat, linear.
fn tex_ref(index: usize, reference: Option<&TextureRef>) -> MTexRef {
    let Some(reference) = reference else {
        return MTexRef {
            texture: index,
            uv: 0,
            transform: None,
            wrap: ["repeat".into(), "repeat".into()],
            filter: ["linear".into(), "linear".into()],
        };
    };
    let wrap = |w: Wrap| match w {
        Wrap::Repeat => "repeat",
        Wrap::ClampToEdge => "clamp",
        Wrap::MirroredRepeat => "mirror",
    };
    let filter = |f: TexelFilter| match f {
        TexelFilter::Linear => "linear",
        TexelFilter::Nearest => "nearest",
    };
    MTexRef {
        texture: index,
        uv: reference.tex_coord,
        transform: reference.transform.map(|t| MTransform {
            offset: t.offset,
            rotation: t.rotation,
            scale: t.scale,
            uv: t.tex_coord,
        }),
        wrap: [wrap(reference.wrap_s).into(), wrap(reference.wrap_t).into()],
        filter: [
            filter(reference.mag_filter).into(),
            filter(reference.min_filter).into(),
        ],
    }
}

/// Encode one texture: `((format, levels), bytes)`.
fn encode_texture(
    texture: &DecodedTexture,
    role: Role,
    encoding: TextureEncoding,
) -> Result<((&'static str, u32), Vec<u8>), String> {
    let wanted = match encoding {
        TextureEncoding::Bc7 => Some(PreparedFormat::Bc7),
        TextureEncoding::Rgba8 => Some(PreparedFormat::Rgba8),
        TextureEncoding::Png => None,
    };
    let name = |format: PreparedFormat| match format {
        PreparedFormat::Bc7 => "bc7",
        _ => "rgba8",
    };
    if let (Some(prepared), Some(format)) = (&texture.prepared, wanted) {
        // Already GPU-ready: reuse the chain (decoding BC7 only when RGBA8
        // was asked for).
        if prepared.format() == format {
            return Ok((
                (name(format), prepared.level_count()),
                prepared.data().to_vec(),
            ));
        }
        if format == PreparedFormat::Rgba8 {
            let chain = prepared.to_rgba8_chain();
            return Ok((("rgba8", chain.level_count()), chain.data().to_vec()));
        }
    }
    let pixels = texture.rgba8();
    match wanted {
        Some(format) => {
            let prepared = PreparedTexture::from_rgba8(
                &pixels,
                texture.width,
                texture.height,
                PrepareOptions {
                    format,
                    srgb: role == Role::Color,
                    normal_map: role == Role::Normal,
                    mips: true,
                },
            );
            let levels = prepared.level_count();
            Ok(((name(format), levels), prepared.data().to_vec()))
        }
        None => {
            use image::ImageEncoder;
            let mut png = Vec::new();
            image::codecs::png::PngEncoder::new_with_quality(
                &mut png,
                image::codecs::png::CompressionType::Best,
                image::codecs::png::FilterType::Adaptive,
            )
            .write_image(
                &pixels,
                texture.width,
                texture.height,
                image::ExtendedColorType::Rgba8,
            )
            .map_err(|error| format!("d3m: png encode: {error}"))?;
            Ok((("png", 1), png))
        }
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: impl IntoIterator<Item = u16>) -> Vec<u8> {
    values.into_iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn attrs_mut(mesh: &mut MMesh) -> impl Iterator<Item = &mut MAttr> {
    [Some(&mut mesh.index), Some(&mut mesh.position)]
        .into_iter()
        .chain([
            mesh.normal.as_mut(),
            mesh.tangent.as_mut(),
            mesh.uv0.as_mut(),
            mesh.uv1.as_mut(),
            mesh.joints.as_mut(),
            mesh.weights.as_mut(),
        ])
        .flatten()
}

type Sections = Vec<(Vec<u8>, Packing)>;

/// One attribute stream: its section (local to the mesh) and manifest entry.
fn push(sections: &mut Sections, bytes: Vec<u8>, packing: Packing, format: &str) -> MAttr {
    sections.push((bytes, packing));
    MAttr {
        section: (sections.len() - 1) as u32,
        format: format.into(),
        min: None,
        max: None,
    }
}

fn encode_uv(sections: &mut Sections, uvs: &[[f32; 2]], options: &WriteOptions) -> MAttr {
    let compress = options.compress;
    if options.quantize {
        let (lo, hi) = bounds(uvs);
        if unorm16_error(&lo, &hi) <= options.uv_tolerance {
            let bytes = u16_bytes(uvs.iter().flat_map(|uv| unorm16_encode(uv, &lo, &hi)));
            let mut attr = push(
                sections,
                bytes,
                Packing::filtered(2, 4, compress),
                "unorm16x2",
            );
            attr.min = Some(lo.to_vec());
            attr.max = Some(hi.to_vec());
            return attr;
        }
    }
    let floats: Vec<f32> = uvs.iter().flatten().copied().collect();
    push(
        sections,
        f32_bytes(&floats),
        Packing::filtered(4, 8, compress),
        "f32x2",
    )
}

/// Optimise and quantise one mesh. Section indices in the returned manifest
/// entry are local to the returned list.
fn encode_mesh(mesh: &Mesh, options: &WriteOptions) -> (MMesh, Sections) {
    let compress = options.compress;
    let mut indices = mesh.indices.clone();
    let order: Option<Vec<u32>> = options.optimize.then(|| {
        indices = vertex_cache(&indices, mesh.positions.len());
        vertex_fetch(&mut indices, mesh.positions.len())
    });
    fn reorder<T: Copy>(values: &[T], order: &Option<Vec<u32>>) -> Vec<T> {
        match order {
            Some(order) if !values.is_empty() => {
                order.iter().map(|&i| values[i as usize]).collect()
            }
            _ => values.to_vec(),
        }
    }
    let positions = reorder(&mesh.positions, &order);
    let n = positions.len();
    let mut sections = Sections::new();

    let index = if n <= 65_536 {
        push(
            &mut sections,
            u16_bytes(indices.iter().map(|&i| i as u16)),
            Packing::filtered(2, 2, compress),
            "u16",
        )
    } else {
        let bytes = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        push(
            &mut sections,
            bytes,
            Packing::filtered(4, 4, compress),
            "u32",
        )
    };

    let position = 'position: {
        if options.quantize {
            let (lo, hi) = bounds(&positions);
            if unorm16_error(&lo, &hi) <= options.position_tolerance {
                let bytes = u16_bytes(positions.iter().flat_map(|p| unorm16_encode(p, &lo, &hi)));
                let mut attr = push(
                    &mut sections,
                    bytes,
                    Packing::filtered(2, 6, compress),
                    "unorm16x3",
                );
                attr.min = Some(lo.to_vec());
                attr.max = Some(hi.to_vec());
                break 'position attr;
            }
        }
        let floats: Vec<f32> = positions.iter().flatten().copied().collect();
        push(
            &mut sections,
            f32_bytes(&floats),
            Packing::filtered(4, 12, compress),
            "f32x3",
        )
    };

    let normal = (!mesh.normals.is_empty()).then(|| {
        let normals = reorder(&mesh.normals, &order);
        if options.quantize {
            let bytes = u16_bytes(
                normals
                    .iter()
                    .flat_map(|n| oct_encode(*n).map(|c| c as u16)),
            );
            push(
                &mut sections,
                bytes,
                Packing::filtered(2, 4, compress),
                "oct16",
            )
        } else {
            let floats: Vec<f32> = normals.iter().flatten().copied().collect();
            push(
                &mut sections,
                f32_bytes(&floats),
                Packing::filtered(4, 12, compress),
                "f32x3",
            )
        }
    });

    let tangent = (!mesh.tangents.is_empty()).then(|| {
        let tangents = reorder(&mesh.tangents, &order);
        if options.quantize {
            let bytes = u16_bytes(tangents.iter().flat_map(|t| {
                let [x, y] = oct_encode([t[0], t[1], t[2]]);
                let sign: i16 = if t[3] < 0.0 { -32767 } else { 32767 };
                [x as u16, y as u16, sign as u16]
            }));
            push(
                &mut sections,
                bytes,
                Packing::filtered(2, 6, compress),
                "oct16s",
            )
        } else {
            let floats: Vec<f32> = tangents.iter().flatten().copied().collect();
            push(
                &mut sections,
                f32_bytes(&floats),
                Packing::filtered(4, 16, compress),
                "f32x4",
            )
        }
    });

    let uv0 = (!mesh.uvs.is_empty())
        .then(|| encode_uv(&mut sections, &reorder(&mesh.uvs, &order), options));
    let uv1 = (!mesh.uvs1.is_empty())
        .then(|| encode_uv(&mut sections, &reorder(&mesh.uvs1, &order), options));

    let (joints, weights) = if mesh.is_skinned() {
        let mut joints = reorder(&mesh.joints, &order);
        let weights = reorder(&mesh.weights, &order);
        // A joint with no weight is irrelevant: zero it so it cannot name
        // a joint outside the skin and so it compresses.
        for (j, w) in joints.iter_mut().zip(&weights) {
            for c in 0..4 {
                if w[c] == 0.0 {
                    j[c] = 0;
                }
            }
        }
        let joints_attr = if joints.iter().flatten().all(|&j| j < 256) {
            let bytes = joints.iter().flatten().map(|&j| j as u8).collect();
            push(
                &mut sections,
                bytes,
                Packing::filtered(1, 4, compress),
                "u8x4",
            )
        } else {
            let bytes = u16_bytes(joints.iter().flatten().copied());
            push(
                &mut sections,
                bytes,
                Packing::filtered(2, 8, compress),
                "u16x4",
            )
        };
        let weights_attr = if options.quantize {
            let bytes = u16_bytes(weights.iter().flat_map(weights_encode));
            push(
                &mut sections,
                bytes,
                Packing::filtered(2, 8, compress),
                "unorm16x4",
            )
        } else {
            let floats: Vec<f32> = weights.iter().flatten().copied().collect();
            push(
                &mut sections,
                f32_bytes(&floats),
                Packing::filtered(4, 16, compress),
                "f32x4",
            )
        };
        (Some(joints_attr), Some(weights_attr))
    } else {
        (None, None)
    };

    (
        MMesh {
            name: mesh.name.clone(),
            material: mesh.material,
            node: mesh.node,
            vertices: n,
            indices: indices.len(),
            index,
            position,
            normal,
            tangent,
            uv0,
            uv1,
            joints,
            weights,
        },
        sections,
    )
}
