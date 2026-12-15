//! `.d3m` loading: validate the container and the manifest, then decode
//! textures and meshes in parallel straight into [`Model`].

use super::container::Container;
use super::manifest::{
    MAttr, MChannel, MClip, MMaterial, MMesh, MNode, MTexRef, MTexture, Manifest,
};
use super::quantize::{oct_decode, unorm16_decode};
use super::{MAX_MESHES, MAX_NODES, MAX_TEXTURES, MAX_VERTICES, par_map};
use crate::model::anim::{AnimClip, Channel, Interpolation, Key, Target};
use crate::model::{
    AlphaMode, Material, Mesh, Model, Node, Skin, TexelFilter, TextureRef, UvTransform, Wrap,
};
use crate::texture::{DecodedTexture, PrepareOptions, PreparedFormat, PreparedTexture};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

pub(super) fn load(bytes: &[u8]) -> Result<Model, String> {
    let container = Container::parse(bytes)?;
    let manifest: Manifest = serde_json::from_slice(container.manifest)
        .map_err(|error| format!("d3m: invalid manifest: {error}"))?;
    if manifest.textures.len() > MAX_TEXTURES
        || manifest.meshes.len() > MAX_MESHES
        || manifest.nodes.len() > MAX_NODES
    {
        return Err("d3m: too many textures, meshes or nodes".into());
    }

    let mut model = Model {
        nodes: read_nodes(&manifest)?,
        ..Model::default()
    };
    model.roots = roots(&model.nodes)?;
    let skins = read_skins(&container, &manifest, model.nodes.len())?;
    let max_joints = skins.iter().map(|s| s.joints.len()).max().unwrap_or(0);

    // Textures and meshes decode in parallel, largest first.
    enum Job<'m> {
        Texture(&'m MTexture),
        Mesh(usize, &'m MMesh),
    }
    enum Done {
        Texture(DecodedTexture),
        Mesh(Mesh),
    }
    let mut jobs: Vec<(u64, usize, Job)> = Vec::new();
    for (i, texture) in manifest.textures.iter().enumerate() {
        let cost = container
            .entry(texture.section as usize)
            .map_or(0, |e| e.raw);
        jobs.push((cost, i, Job::Texture(texture)));
    }
    for (i, mesh) in manifest.meshes.iter().enumerate() {
        jobs.push((
            mesh.vertices as u64 * 32,
            manifest.textures.len() + i,
            Job::Mesh(i, mesh),
        ));
    }
    jobs.sort_by_key(|job| std::cmp::Reverse(job.0));
    let done = par_map(&jobs, |(_, _, job)| match job {
        Job::Texture(texture) => read_texture(&container, texture).map(Done::Texture),
        Job::Mesh(index, mesh) => {
            read_mesh(&container, *index, mesh, &manifest, max_joints).map(Done::Mesh)
        }
    })?;
    let mut textures: Vec<Option<DecodedTexture>> = vec![None; manifest.textures.len()];
    let mut meshes: Vec<Option<Mesh>> = vec![None; manifest.meshes.len()];
    for ((_, slot, _), result) in jobs.iter().zip(done) {
        match result {
            Done::Texture(texture) => textures[*slot] = Some(texture),
            Done::Mesh(mesh) => meshes[*slot - manifest.textures.len()] = Some(mesh),
        }
    }
    let textures: Vec<DecodedTexture> = textures.into_iter().map(|t| t.expect("decoded")).collect();
    model.meshes = meshes.into_iter().map(|m| m.expect("decoded")).collect();

    for material in &manifest.materials {
        model.materials.push(read_material(material, &textures)?);
    }
    for (index, mesh) in model.meshes.iter().enumerate() {
        if mesh.material >= model.materials.len() {
            return Err(format!("d3m: mesh {index} names a missing material"));
        }
    }
    model.skins = skins;
    let mut times_cache: HashMap<u32, Vec<f32>> = HashMap::new();
    for clip in &manifest.clips {
        model.clips.push(read_clip(
            &container,
            clip,
            model.nodes.len(),
            &mut times_cache,
        )?);
    }
    Ok(model)
}

fn finite<const N: usize>(values: &[f32; N]) -> bool {
    values.iter().all(|v| v.is_finite())
}

fn read_nodes(manifest: &Manifest) -> Result<Vec<Node>, String> {
    let count = manifest.nodes.len();
    manifest
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node): (usize, &MNode)| {
            let rotation = Quat::from_array(node.rotation);
            if !finite(&node.translation)
                || !finite(&node.scale)
                || !rotation.is_finite()
                || rotation.length_squared() < 1e-12
            {
                return Err(format!("d3m: node {index} has an invalid transform"));
            }
            if node.children.iter().any(|&c| c >= count) {
                return Err(format!("d3m: node {index} names a missing child"));
            }
            if node.mesh.is_some_and(|m| m >= manifest.meshes.len())
                || node.skin.is_some_and(|s| s >= manifest.skins.len())
            {
                return Err(format!("d3m: node {index} names a missing mesh or skin"));
            }
            Ok(Node {
                name: node.name.clone(),
                translation: Vec3::from(node.translation),
                rotation: rotation.normalize(),
                scale: Vec3::from(node.scale),
                children: node.children.clone(),
                mesh: node.mesh,
                skin: node.skin,
            })
        })
        .collect()
}

/// Roots are nodes nobody names as a child; every node must be reached from
/// one exactly once (a forest: no shared children, no cycles).
fn roots(nodes: &[Node]) -> Result<Vec<usize>, String> {
    let mut has_parent = vec![false; nodes.len()];
    for node in nodes {
        for &child in &node.children {
            if std::mem::replace(&mut has_parent[child], true) {
                return Err(format!("d3m: node {child} has more than one parent"));
            }
        }
    }
    let roots: Vec<usize> = (0..nodes.len()).filter(|&i| !has_parent[i]).collect();
    let mut seen = vec![false; nodes.len()];
    let mut stack = roots.clone();
    while let Some(index) = stack.pop() {
        if std::mem::replace(&mut seen[index], true) {
            return Err(format!("d3m: node {index} is reachable twice"));
        }
        stack.extend(nodes[index].children.iter().copied());
    }
    if let Some(index) = seen.iter().position(|s| !s) {
        return Err(format!("d3m: node {index} is part of a cycle"));
    }
    Ok(roots)
}

fn read_texture(container: &Container, texture: &MTexture) -> Result<DecodedTexture, String> {
    let section = texture.section as usize;
    let (srgb, normal_map) = match texture.usage.as_str() {
        "color" => (true, false),
        "normal" => (false, true),
        "data" => (false, false),
        other => return Err(format!("d3m: unknown texture usage '{other}'")),
    };
    match texture.format.as_str() {
        "bc7" | "rgba8" => {
            let format = if texture.format == "bc7" {
                PreparedFormat::Bc7
            } else {
                PreparedFormat::Rgba8
            };
            if texture.width == 0
                || texture.height == 0
                || texture.width > 16384
                || texture.height > 16384
                || texture.levels == 0
                || texture.levels > crate::texture::mip_levels_for(texture.width, texture.height)
            {
                return Err(format!(
                    "d3m: texture {}x{} with {} levels is invalid",
                    texture.width, texture.height, texture.levels
                ));
            }
            let expected: usize = (0..texture.levels)
                .map(|l| {
                    format.level_bytes((texture.width >> l).max(1), (texture.height >> l).max(1))
                })
                .sum();
            let data = container.section(section, expected)?.into_owned();
            let prepared =
                PreparedTexture::new(format, texture.width, texture.height, texture.levels, data)
                    .map_err(|error| format!("d3m: {error}"))?;
            Ok(DecodedTexture::from_prepared(Arc::new(prepared)))
        }
        "png" | "jpeg" => {
            let entry = container
                .entry(section)
                .ok_or_else(|| format!("d3m: section {section} does not exist"))?;
            let limit = u64::from(texture.width) * u64::from(texture.height) * 8 + (1 << 16);
            if texture.width > 16384 || texture.height > 16384 || entry.raw > limit {
                return Err(format!("d3m: texture section {section} is too large"));
            }
            let bytes = container.section(section, entry.raw as usize)?;
            let decoded = crate::texture::decode_rgba8(&bytes)
                .map_err(|error| format!("d3m: texture section {section}: {error}"))?;
            if (decoded.width, decoded.height) != (texture.width, texture.height)
                || texture.levels != 1
            {
                return Err(format!("d3m: texture section {section} has the wrong size"));
            }
            // Build the chain here, once, so every material shares it and
            // the upload needs no GPU mip generation.
            let prepared = PreparedTexture::from_rgba8(
                &decoded.pixels,
                decoded.width,
                decoded.height,
                PrepareOptions {
                    format: PreparedFormat::Rgba8,
                    srgb,
                    normal_map,
                    mips: true,
                },
            );
            Ok(DecodedTexture::from_prepared(Arc::new(prepared)))
        }
        other => Err(format!("d3m: unknown texture format '{other}'")),
    }
}

/// Element size in bytes of an attribute format, with its component count.
fn attr_size(format: &str) -> Option<usize> {
    Some(match format {
        "f32x4" => 16,
        "f32x3" => 12,
        "f32x2" => 8,
        "unorm16x4" | "u16x4" => 8,
        "unorm16x3" | "oct16s" => 6,
        "unorm16x2" | "oct16" | "u8x4" | "unorm8x4" | "u32" => 4,
        "u16" => 2,
        _ => return None,
    })
}

fn stream<'a>(
    container: &Container<'a>,
    attr: &MAttr,
    count: usize,
    what: &str,
    allowed: &[&str],
) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    if !allowed.contains(&attr.format.as_str()) {
        return Err(format!("d3m: {what} cannot use format '{}'", attr.format));
    }
    let size = attr_size(&attr.format).expect("allowed formats have sizes");
    container.section(attr.section as usize, count * size)
}

fn range<const N: usize>(attr: &MAttr, what: &str) -> Result<([f32; N], [f32; N]), String> {
    let bad = || format!("d3m: {what} needs a {N}-component min and max");
    let lo: [f32; N] = attr
        .min
        .as_deref()
        .ok_or_else(bad)?
        .try_into()
        .map_err(|_| bad())?;
    let hi: [f32; N] = attr
        .max
        .as_deref()
        .ok_or_else(bad)?
        .try_into()
        .map_err(|_| bad())?;
    if !finite(&lo) || !finite(&hi) {
        return Err(bad());
    }
    Ok((lo, hi))
}

fn f32s<const N: usize>(bytes: &[u8]) -> Vec<[f32; N]> {
    bytes
        .chunks_exact(N * 4)
        .map(|c| {
            std::array::from_fn(|i| {
                f32::from_le_bytes(c[i * 4..i * 4 + 4].try_into().expect("f32"))
            })
        })
        .collect()
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    let (words, _) = bytes.as_chunks::<4>();
    words.iter().map(|&w| f32::from_le_bytes(w)).collect()
}

fn u16s<const N: usize>(bytes: &[u8]) -> impl Iterator<Item = [u16; N]> + '_ {
    bytes
        .chunks_exact(N * 2)
        .map(|c| std::array::from_fn(|i| u16::from_le_bytes([c[i * 2], c[i * 2 + 1]])))
}

fn read_vec3(
    container: &Container,
    attr: &MAttr,
    n: usize,
    what: &str,
) -> Result<Vec<[f32; 3]>, String> {
    let bytes = stream(container, attr, n, what, &["f32x3", "unorm16x3", "oct16"])?;
    let values: Vec<[f32; 3]> = match attr.format.as_str() {
        "f32x3" => f32s::<3>(&bytes),
        "oct16" => u16s::<2>(&bytes)
            .map(|q| oct_decode([q[0] as i16, q[1] as i16]))
            .collect(),
        _ => {
            let (lo, hi) = range::<3>(attr, what)?;
            u16s::<3>(&bytes)
                .map(|q| unorm16_decode(&q, &lo, &hi))
                .collect()
        }
    };
    if values.iter().any(|v| !finite(v)) {
        return Err(format!("d3m: {what} has a non-finite value"));
    }
    Ok(values)
}

fn read_uv(
    container: &Container,
    attr: &MAttr,
    n: usize,
    what: &str,
) -> Result<Vec<[f32; 2]>, String> {
    let bytes = stream(container, attr, n, what, &["f32x2", "unorm16x2"])?;
    let values: Vec<[f32; 2]> = if attr.format == "f32x2" {
        f32s::<2>(&bytes)
    } else {
        let (lo, hi) = range::<2>(attr, what)?;
        u16s::<2>(&bytes)
            .map(|q| unorm16_decode(&q, &lo, &hi))
            .collect()
    };
    if values.iter().any(|v| !finite(v)) {
        return Err(format!("d3m: {what} has a non-finite value"));
    }
    Ok(values)
}

fn read_mesh(
    container: &Container,
    index: usize,
    mesh: &MMesh,
    manifest: &Manifest,
    max_joints: usize,
) -> Result<Mesh, String> {
    let n = mesh.vertices;
    if n == 0 || n > MAX_VERTICES {
        return Err(format!("d3m: mesh {index} has {n} vertices"));
    }
    if mesh.indices == 0 || !mesh.indices.is_multiple_of(3) || mesh.indices > MAX_VERTICES * 6 {
        return Err(format!("d3m: mesh {index} has {} indices", mesh.indices));
    }
    if mesh.node.is_some_and(|node| node >= manifest.nodes.len()) {
        return Err(format!("d3m: mesh {index} names a missing node"));
    }
    let what = |attr: &str| format!("mesh {index} {attr}");
    let positions = read_vec3(container, &mesh.position, n, &what("positions"))?;
    if mesh.position.format == "oct16" {
        return Err(format!("d3m: mesh {index} positions cannot be octahedral"));
    }
    let normals = match &mesh.normal {
        Some(attr) if attr.format != "unorm16x3" => {
            read_vec3(container, attr, n, &what("normals"))?
        }
        Some(_) => return Err(format!("d3m: mesh {index} normals cannot be unorm16")),
        None => Vec::new(),
    };
    let tangents = match &mesh.tangent {
        Some(attr) => {
            let bytes = stream(container, attr, n, &what("tangents"), &["f32x4", "oct16s"])?;
            let values: Vec<[f32; 4]> = if attr.format == "f32x4" {
                f32s::<4>(&bytes)
            } else {
                u16s::<3>(&bytes)
                    .map(|q| {
                        let t = oct_decode([q[0] as i16, q[1] as i16]);
                        [t[0], t[1], t[2], if (q[2] as i16) < 0 { -1.0 } else { 1.0 }]
                    })
                    .collect()
            };
            if values.iter().any(|v| !finite(v)) {
                return Err(format!("d3m: mesh {index} tangents are not finite"));
            }
            values
        }
        None => Vec::new(),
    };
    let uvs = match &mesh.uv0 {
        Some(attr) => read_uv(container, attr, n, &what("uv0"))?,
        None => Vec::new(),
    };
    let uvs1 = match &mesh.uv1 {
        Some(attr) => read_uv(container, attr, n, &what("uv1"))?,
        None => Vec::new(),
    };
    let joints: Vec<[u16; 4]> = match &mesh.joints {
        Some(attr) => {
            let bytes = stream(container, attr, n, &what("joints"), &["u8x4", "u16x4"])?;
            let joints: Vec<[u16; 4]> = if attr.format == "u8x4" {
                let (quads, _) = bytes.as_chunks::<4>();
                quads.iter().map(|q| q.map(u16::from)).collect()
            } else {
                u16s::<4>(&bytes).collect()
            };
            if joints.iter().flatten().any(|&j| j as usize >= max_joints) {
                return Err(format!("d3m: mesh {index} names a joint no skin has"));
            }
            joints
        }
        None => Vec::new(),
    };
    let weights: Vec<[f32; 4]> = match &mesh.weights {
        Some(attr) => {
            let bytes = stream(
                container,
                attr,
                n,
                &what("weights"),
                &["f32x4", "unorm16x4", "unorm8x4"],
            )?;
            let weights: Vec<[f32; 4]> = match attr.format.as_str() {
                "f32x4" => f32s::<4>(&bytes),
                "unorm16x4" => u16s::<4>(&bytes)
                    .map(|q| q.map(|v| f32::from(v) / 65535.0))
                    .collect(),
                _ => {
                    let (quads, _) = bytes.as_chunks::<4>();
                    quads
                        .iter()
                        .map(|q| q.map(|v| f32::from(v) / 255.0))
                        .collect()
                }
            };
            if weights.iter().any(|w| !finite(w)) {
                return Err(format!("d3m: mesh {index} weights are not finite"));
            }
            weights
        }
        None => Vec::new(),
    };
    if joints.is_empty() != weights.is_empty() {
        return Err(format!("d3m: mesh {index} needs both joints and weights"));
    }
    let index_bytes = stream(
        container,
        &mesh.index,
        mesh.indices,
        &what("indices"),
        &["u16", "u32"],
    )?;
    let indices: Vec<u32> = if mesh.index.format == "u16" {
        let (pairs, _) = index_bytes.as_chunks::<2>();
        pairs
            .iter()
            .map(|&c| u32::from(u16::from_le_bytes(c)))
            .collect()
    } else {
        let (quads, _) = index_bytes.as_chunks::<4>();
        quads.iter().map(|&c| u32::from_le_bytes(c)).collect()
    };
    if let Some(bad) = indices.iter().find(|&&i| i as usize >= n) {
        return Err(format!(
            "d3m: mesh {index} index {bad} is outside {n} vertices"
        ));
    }
    Ok(Mesh {
        name: mesh.name.clone(),
        positions,
        normals,
        uvs,
        uvs1,
        tangents,
        joints,
        weights,
        indices,
        material: mesh.material,
        node: mesh.node,
    })
}

fn wrap(value: &str) -> Result<Wrap, String> {
    Ok(match value {
        "repeat" => Wrap::Repeat,
        "clamp" => Wrap::ClampToEdge,
        "mirror" => Wrap::MirroredRepeat,
        other => return Err(format!("d3m: unknown wrap mode '{other}'")),
    })
}

fn filter(value: &str) -> Result<TexelFilter, String> {
    Ok(match value {
        "linear" => TexelFilter::Linear,
        "nearest" => TexelFilter::Nearest,
        other => return Err(format!("d3m: unknown filter '{other}'")),
    })
}

fn texture_ref(
    reference: Option<&MTexRef>,
    textures: &[DecodedTexture],
) -> Result<Option<TextureRef>, String> {
    let Some(reference) = reference else {
        return Ok(None);
    };
    let texture = textures
        .get(reference.texture)
        .ok_or_else(|| format!("d3m: material names missing texture {}", reference.texture))?;
    if reference.uv > 1
        || reference
            .transform
            .as_ref()
            .is_some_and(|t| t.uv.is_some_and(|uv| uv > 1))
    {
        return Err("d3m: material uses a UV set other than 0 or 1".into());
    }
    let transform = match &reference.transform {
        Some(t) => {
            if !finite(&t.offset) || !t.rotation.is_finite() || !finite(&t.scale) {
                return Err("d3m: material has a non-finite UV transform".into());
            }
            Some(UvTransform {
                offset: t.offset,
                rotation: t.rotation,
                scale: t.scale,
                tex_coord: t.uv,
            })
        }
        None => None,
    };
    Ok(Some(TextureRef {
        texture: texture.clone(),
        tex_coord: reference.uv,
        transform,
        wrap_s: wrap(&reference.wrap[0])?,
        wrap_t: wrap(&reference.wrap[1])?,
        mag_filter: filter(&reference.filter[0])?,
        min_filter: filter(&reference.filter[1])?,
    }))
}

fn read_material(source: &MMaterial, textures: &[DecodedTexture]) -> Result<Material, String> {
    let factors_ok = finite(&source.base_color)
        && finite(&source.emissive)
        && [
            source.metallic,
            source.roughness,
            source.emissive_strength,
            source.alpha_cutoff,
            source.normal_scale,
            source.occlusion_strength,
        ]
        .iter()
        .all(|v| v.is_finite());
    if !factors_ok {
        return Err(format!(
            "d3m: material '{}' has a non-finite factor",
            source.name
        ));
    }
    let base_color_map = texture_ref(source.base_color_texture.as_ref(), textures)?;
    Ok(Material {
        name: source.name.clone(),
        base_color: source.base_color,
        base_color_texture: base_color_map.as_ref().map(|m| m.texture.clone()),
        double_sided: source.double_sided,
        metallic_roughness_texture: texture_ref(
            source.metallic_roughness_texture.as_ref(),
            textures,
        )?,
        normal_texture: texture_ref(source.normal_texture.as_ref(), textures)?,
        normal_scale: source.normal_scale,
        occlusion_texture: texture_ref(source.occlusion_texture.as_ref(), textures)?,
        occlusion_strength: source.occlusion_strength,
        emissive_texture: texture_ref(source.emissive_texture.as_ref(), textures)?,
        emissive_factor: source.emissive,
        emissive_strength: source.emissive_strength,
        base_color_map,
        metallic_factor: source.metallic,
        roughness_factor: source.roughness,
        alpha_mode: match source.alpha_mode.as_str() {
            "opaque" => AlphaMode::Opaque,
            "mask" => AlphaMode::Mask,
            "blend" => AlphaMode::Blend,
            other => return Err(format!("d3m: unknown alpha mode '{other}'")),
        },
        alpha_cutoff: source.alpha_cutoff,
        unsupported: source.unsupported.clone(),
    })
}

fn read_skins(
    container: &Container,
    manifest: &Manifest,
    node_count: usize,
) -> Result<Vec<Skin>, String> {
    manifest
        .skins
        .iter()
        .enumerate()
        .map(|(index, skin)| {
            if skin.joints.iter().any(|&j| j >= node_count) {
                return Err(format!("d3m: skin {index} names a missing joint node"));
            }
            let inverse_binds = match skin.inverse_binds {
                Some(section) => {
                    let bytes = container.section(section as usize, skin.joints.len() * 64)?;
                    let matrices = f32s::<16>(&bytes);
                    if matrices.iter().any(|m| !finite(m)) {
                        return Err(format!("d3m: skin {index} has a non-finite matrix"));
                    }
                    matrices.iter().map(Mat4::from_cols_array).collect()
                }
                None => vec![Mat4::IDENTITY; skin.joints.len()],
            };
            Ok(Skin {
                joints: skin.joints.clone(),
                inverse_binds,
            })
        })
        .collect()
}

fn read_clip(
    container: &Container,
    clip: &MClip,
    node_count: usize,
    times_cache: &mut HashMap<u32, Vec<f32>>,
) -> Result<AnimClip, String> {
    if !clip.duration.is_finite() || clip.duration < 0.0 {
        return Err(format!("d3m: clip '{}' has an invalid duration", clip.name));
    }
    let mut channels = Vec::with_capacity(clip.channels.len());
    for channel in &clip.channels {
        channels.push(read_channel(
            container,
            clip,
            channel,
            node_count,
            times_cache,
        )?);
    }
    Ok(AnimClip {
        name: clip.name.clone(),
        duration: clip.duration,
        channels,
    })
}

fn read_channel(
    container: &Container,
    clip: &MClip,
    channel: &MChannel,
    node_count: usize,
    times_cache: &mut HashMap<u32, Vec<f32>>,
) -> Result<Channel, String> {
    let bad = |what: &str| format!("d3m: clip '{}' channel {what}", clip.name);
    if channel.node >= node_count {
        return Err(bad("names a missing node"));
    }
    let target = match channel.target.as_str() {
        "translation" => Target::Translation,
        "rotation" => Target::Rotation,
        "scale" => Target::Scale,
        _ => return Err(bad("has an unknown target")),
    };
    let interpolation = match channel.interpolation.as_str() {
        "step" => Interpolation::Step,
        "linear" => Interpolation::Linear,
        "cubic" => Interpolation::CubicSpline,
        _ => return Err(bad("has an unknown interpolation")),
    };
    let n = channel.keys;
    if n == 0 || n > MAX_VERTICES {
        return Err(bad("has no keys or too many"));
    }
    let times = match times_cache.entry(channel.times) {
        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
        std::collections::hash_map::Entry::Vacant(entry) => {
            let bytes = container.section(channel.times as usize, n * 4)?;
            entry.insert(f32_values(&bytes))
        }
    };
    if times.len() != n {
        return Err(bad("shares a times section of another length"));
    }
    if times.iter().any(|t| !t.is_finite() || *t < 0.0)
        || times.windows(2).any(|w| w[0] > w[1])
        || times[n - 1] > clip.duration + 1e-4
    {
        return Err(bad("has invalid key times"));
    }
    let comps = if target == Target::Rotation { 4 } else { 3 };
    let per_key = if interpolation == Interpolation::CubicSpline {
        3
    } else {
        1
    };
    let bytes = container.section(channel.values as usize, n * per_key * comps * 4)?;
    let floats = f32_values(&bytes);
    if floats.iter().any(|v| !v.is_finite()) {
        return Err(bad("has a non-finite value"));
    }
    let vec4 = |at: usize| -> [f32; 4] {
        let mut v = [0.0; 4];
        v[..comps].copy_from_slice(&floats[at..at + comps]);
        v
    };
    let keys = (0..n)
        .map(|k| {
            let base = k * per_key * comps;
            if per_key == 3 {
                Key {
                    time: times[k],
                    in_tangent: vec4(base),
                    value: vec4(base + comps),
                    out_tangent: vec4(base + 2 * comps),
                }
            } else {
                Key {
                    time: times[k],
                    value: vec4(base),
                    in_tangent: [0.0; 4],
                    out_tangent: [0.0; 4],
                }
            }
        })
        .collect();
    Ok(Channel {
        node: channel.node,
        target,
        interpolation,
        keys,
    })
}
