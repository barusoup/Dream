//! `.d3m` loading: validate the container and the manifest, then decode
//! textures and meshes in parallel straight into [`Model`].

use super::container::{Container, Section};
use super::manifest::{
    MAttr, MChannel, MClip, MMaterial, MMesh, MNode, MTexRef, MTexture, Manifest,
};
use super::quantize::{oct_decode, unorm16_decode};
use super::{
    MAX_CHANNELS, MAX_CLIPS, MAX_DECODED_BYTES, MAX_MATERIALS, MAX_MESHES, MAX_NODES, MAX_SKINS,
    MAX_TEXTURES, MAX_VERTICES, par_map,
};
use crate::model::anim::{AnimClip, Channel, Interpolation, Key, Target};
use crate::model::{
    AlphaMode, Material, Mesh, Model, Node, Skin, TexelFilter, TextureRef, UvTransform, Wrap,
};
use crate::texture::{
    DecodedTexture, PrepareOptions, PreparedFormat, PreparedTexture, mip_levels_for,
};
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
        || manifest.materials.len() > MAX_MATERIALS
        || manifest.skins.len() > MAX_SKINS
        || manifest.clips.len() > MAX_CLIPS
    {
        return Err("d3m: too many textures, meshes, materials, nodes, skins or clips".into());
    }
    check_budget(&container, &manifest)?;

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

/// Reject a manifest whose decoded payload would exceed the memory budget
/// before any large allocation or decompression starts.
fn check_budget(container: &Container, manifest: &Manifest) -> Result<(), String> {
    // Count the parsed manifest structures and the model strings cloned from
    // them as well as the decoded payload.
    let mut total = 0u64;
    fn add(total: &mut u64, bytes: u64) -> Result<(), String> {
        *total = total.saturating_add(bytes);
        if *total > MAX_DECODED_BYTES {
            return Err(format!(
                "d3m: model payload exceeds the {} MiB decoded-size limit",
                MAX_DECODED_BYTES >> 20
            ));
        }
        Ok(())
    }
    add(
        &mut total,
        (container.manifest.len() as u64).saturating_mul(2),
    )?;
    for texture in &manifest.textures {
        match texture_kind(texture, container)? {
            TextureKind::Prepared { expected, .. } => add(&mut total, expected as u64)?,
            TextureKind::Encoded { .. } => {
                let pixels = u64::from(texture.width) * u64::from(texture.height) * 4;
                let chain: u64 = (0..mip_levels_for(texture.width, texture.height))
                    .map(|level| {
                        u64::from((texture.width >> level).max(1))
                            * u64::from((texture.height >> level).max(1))
                            * 4
                    })
                    .sum();
                // Decoded section buffer, image decode working set and the
                // prepared chain can coexist in one texture task.
                let section = container
                    .entry(texture.section as usize)
                    .map_or(0, |entry| entry.raw);
                add(
                    &mut total,
                    section
                        .saturating_add(pixels.saturating_mul(2))
                        .saturating_add(chain),
                )?;
            }
        }
    }
    for (index, mesh) in manifest.meshes.iter().enumerate() {
        let n = mesh.vertices;
        if n == 0 || n > MAX_VERTICES {
            return Err(format!("d3m: mesh {index} has {n} vertices"));
        }
        if mesh.indices == 0 || !mesh.indices.is_multiple_of(3) || mesh.indices > MAX_VERTICES * 6 {
            return Err(format!("d3m: mesh {index} has {} indices", mesh.indices));
        }
        let vertices = n as u64;
        let mut bytes = vertices * (12 + 4) + mesh.indices as u64 * 4;
        if mesh.normal.is_some() {
            bytes += vertices * 12;
        }
        if mesh.tangent.is_some() {
            bytes += vertices * 16;
        }
        if mesh.uv0.is_some() {
            bytes += vertices * 8;
        }
        if mesh.uv1.is_some() {
            bytes += vertices * 8;
        }
        if mesh.joints.is_some() {
            bytes += vertices * 8;
        }
        if mesh.weights.is_some() {
            bytes += vertices * 16;
        }
        // Attributes decode one section at a time; allow the largest decoded
        // section buffer beside the final arrays.
        let raw_of = |attr: &MAttr| {
            container
                .entry(attr.section as usize)
                .map_or(0, |entry| entry.raw)
        };
        let mut max_section = raw_of(&mesh.index);
        for attr in [
            Some(&mesh.position),
            mesh.normal.as_ref(),
            mesh.tangent.as_ref(),
            mesh.uv0.as_ref(),
            mesh.uv1.as_ref(),
            mesh.joints.as_ref(),
            mesh.weights.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            max_section = max_section.max(raw_of(attr));
        }
        add(&mut total, bytes.saturating_add(max_section))?;
    }
    for skin in &manifest.skins {
        // Joint indices plus one 4x4 matrix per joint (identity when the
        // section is absent), and a temporary decoded inverse-bind section.
        add(&mut total, skin.joints.len() as u64 * 132)?;
    }
    let mut channels = 0usize;
    let key_bytes = std::mem::size_of::<Key>() as u64;
    for (index, clip) in manifest.clips.iter().enumerate() {
        channels = channels.saturating_add(clip.channels.len());
        if channels > MAX_CHANNELS {
            return Err("d3m: too many animation channels".into());
        }
        for channel in &clip.channels {
            if channel.keys == 0 || channel.keys > MAX_VERTICES {
                return Err(format!(
                    "d3m: clip {index} has a channel with no keys or too many"
                ));
            }
            // Keys persist; the largest channel also holds its decoded value
            // section and a shared times vector while reading.
            add(&mut total, channel.keys as u64 * (key_bytes + 52))?;
        }
    }
    Ok(())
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
            let length_squared = rotation.length_squared();
            if !finite(&node.translation)
                || !finite(&node.scale)
                || !rotation.is_finite()
                || !length_squared.is_finite()
                || length_squared < 1e-12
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
pub(super) fn roots(nodes: &[Node]) -> Result<Vec<usize>, String> {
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

/// How a texture manifest entry is stored. `expected` is the exact byte
/// length of a prepared chain; encoded images are bounded by the declared
/// dimensions before decoding.
enum TextureKind {
    Prepared {
        format: PreparedFormat,
        expected: usize,
    },
    Encoded {
        srgb: bool,
        normal_map: bool,
    },
}

fn texture_kind(texture: &MTexture, container: &Container) -> Result<TextureKind, String> {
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
                || texture.levels > mip_levels_for(texture.width, texture.height)
            {
                return Err(format!(
                    "d3m: texture {}x{} with {} levels is invalid",
                    texture.width, texture.height, texture.levels
                ));
            }
            let mut expected = 0usize;
            for level in 0..texture.levels {
                let width = (texture.width >> level).max(1);
                let height = (texture.height >> level).max(1);
                expected = expected
                    .checked_add(format.level_bytes(width, height))
                    .ok_or("d3m: texture chain is too large")?;
            }
            let section = texture.section as usize;
            let entry = container
                .entry(section)
                .ok_or_else(|| format!("d3m: section {section} does not exist"))?;
            if entry.lane != 0 || entry.stride != 0 {
                return Err(format!("d3m: texture section {section} cannot be filtered"));
            }
            if entry.raw != expected as u64 {
                return Err(format!(
                    "d3m: section {section} holds {} bytes, expected {expected}",
                    entry.raw
                ));
            }
            Ok(TextureKind::Prepared { format, expected })
        }
        "png" | "jpeg" => {
            if texture.width == 0
                || texture.height == 0
                || texture.width > 16384
                || texture.height > 16384
                || texture.levels != 1
            {
                return Err(format!(
                    "d3m: texture {}x{} with {} levels is invalid",
                    texture.width, texture.height, texture.levels
                ));
            }
            let section = texture.section as usize;
            let entry = container
                .entry(section)
                .ok_or_else(|| format!("d3m: section {section} does not exist"))?;
            if entry.lane != 0 || entry.stride != 0 {
                return Err(format!("d3m: texture section {section} cannot be filtered"));
            }
            let limit = u64::from(texture.width) * u64::from(texture.height) * 8 + (1 << 16);
            if entry.raw > limit {
                return Err(format!("d3m: texture section {section} is too large"));
            }
            Ok(TextureKind::Encoded { srgb, normal_map })
        }
        other => Err(format!("d3m: unknown texture format '{other}'")),
    }
}

fn read_texture(container: &Container, texture: &MTexture) -> Result<DecodedTexture, String> {
    let section_index = texture.section as usize;
    match texture_kind(texture, container)? {
        TextureKind::Prepared { format, expected } => {
            let data = container
                .decode(section_index, expected)?
                .into_data()
                .into_owned();
            let prepared =
                PreparedTexture::new(format, texture.width, texture.height, texture.levels, data)
                    .map_err(|error| format!("d3m: {error}"))?;
            Ok(DecodedTexture::from_prepared(Arc::new(prepared)))
        }
        TextureKind::Encoded { srgb, normal_map } => {
            let entry = container
                .entry(section_index)
                .ok_or_else(|| format!("d3m: section {section_index} does not exist"))?;
            let section = container.decode(section_index, entry.raw as usize)?;
            let bytes = section.into_data();
            let image_format = if texture.format == "png" {
                image::ImageFormat::Png
            } else {
                image::ImageFormat::Jpeg
            };
            let mut reader =
                image::ImageReader::with_format(std::io::Cursor::new(&bytes[..]), image_format);
            let mut limits = image::Limits::default();
            limits.max_image_width = Some(texture.width);
            limits.max_image_height = Some(texture.height);
            limits.max_alloc =
                Some(u64::from(texture.width) * u64::from(texture.height) * 8 + (1 << 20));
            reader.limits(limits);
            let decoded = reader
                .decode()
                .map_err(|error| format!("d3m: texture section {section_index}: {error}"))?
                .into_rgba8();
            if (decoded.width(), decoded.height()) != (texture.width, texture.height) {
                return Err(format!(
                    "d3m: texture section {section_index} has the wrong size"
                ));
            }
            // Build the chain here, once, so every material shares it and
            // the upload needs no GPU mip generation.
            let prepared = PreparedTexture::from_rgba8(
                decoded.as_raw(),
                decoded.width(),
                decoded.height(),
                PrepareOptions {
                    format: PreparedFormat::Rgba8,
                    srgb,
                    normal_map,
                    mips: true,
                },
            );
            Ok(DecodedTexture::from_prepared(Arc::new(prepared)))
        }
    }
}

/// Element size in bytes of an attribute format.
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
) -> Result<Section<'a>, String> {
    if !allowed.contains(&attr.format.as_str()) {
        return Err(format!("d3m: {what} cannot use format '{}'", attr.format));
    }
    let size = attr_size(&attr.format).expect("allowed formats have sizes");
    let expected = count
        .checked_mul(size)
        .ok_or_else(|| format!("d3m: {what} is too large"))?;
    container
        .decode(attr.section as usize, expected)
        .map_err(|error| format!("{error} ({what})"))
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
    if !finite(&lo) || !finite(&hi) || (0..N).any(|c| lo[c] > hi[c]) {
        return Err(bad());
    }
    Ok((lo, hi))
}

fn rd_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn rd_f32(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(bytes[at..at + 4].try_into().expect("f32"))
}

fn read_vec3(
    container: &Container,
    attr: &MAttr,
    n: usize,
    what: &str,
) -> Result<Vec<[f32; 3]>, String> {
    let section = stream(container, attr, n, what, &["f32x3", "unorm16x3", "oct16"])?;
    let mut values = Vec::with_capacity(n);
    let mut bad = false;
    match attr.format.as_str() {
        "f32x3" => section.for_each_chunk(12, |c| {
            let v = [rd_f32(c, 0), rd_f32(c, 4), rd_f32(c, 8)];
            bad |= !finite(&v);
            values.push(v);
        }),
        "oct16" => section.for_each_chunk(4, |c| {
            values.push(oct_decode([rd_u16(c, 0) as i16, rd_u16(c, 2) as i16]));
        }),
        _ => {
            let (lo, hi) = range::<3>(attr, what)?;
            section.for_each_chunk(6, |c| {
                let q = [rd_u16(c, 0), rd_u16(c, 2), rd_u16(c, 4)];
                let v = unorm16_decode(&q, &lo, &hi);
                bad |= !finite(&v);
                values.push(v);
            });
        }
    }
    if bad {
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
    let section = stream(container, attr, n, what, &["f32x2", "unorm16x2"])?;
    let mut values = Vec::with_capacity(n);
    let mut bad = false;
    if attr.format == "f32x2" {
        section.for_each_chunk(8, |c| {
            let v = [rd_f32(c, 0), rd_f32(c, 4)];
            bad |= !finite(&v);
            values.push(v);
        });
    } else {
        let (lo, hi) = range::<2>(attr, what)?;
        section.for_each_chunk(4, |c| {
            let q = [rd_u16(c, 0), rd_u16(c, 2)];
            let v = unorm16_decode(&q, &lo, &hi);
            bad |= !finite(&v);
            values.push(v);
        });
    }
    if bad {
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
    if mesh.position.format == "oct16" {
        return Err(format!("d3m: mesh {index} positions cannot be octahedral"));
    }
    let positions = read_vec3(container, &mesh.position, n, &what("positions"))?;
    let normals = match &mesh.normal {
        Some(attr) => {
            if attr.format == "unorm16x3" {
                return Err(format!("d3m: mesh {index} normals cannot be unorm16"));
            }
            read_vec3(container, attr, n, &what("normals"))?
        }
        None => Vec::new(),
    };
    let tangents = match &mesh.tangent {
        Some(attr) => {
            let section = stream(container, attr, n, &what("tangents"), &["f32x4", "oct16s"])?;
            let mut values = Vec::with_capacity(n);
            let mut bad = false;
            if attr.format == "f32x4" {
                section.for_each_chunk(16, |c| {
                    let v = [rd_f32(c, 0), rd_f32(c, 4), rd_f32(c, 8), rd_f32(c, 12)];
                    bad |= !finite(&v);
                    values.push(v);
                });
            } else {
                section.for_each_chunk(6, |c| {
                    let t = oct_decode([rd_u16(c, 0) as i16, rd_u16(c, 2) as i16]);
                    let sign = if (rd_u16(c, 4) as i16) < 0 { -1.0 } else { 1.0 };
                    values.push([t[0], t[1], t[2], sign]);
                });
            }
            if bad {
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
            let section = stream(container, attr, n, &what("joints"), &["u8x4", "u16x4"])?;
            let mut joints = Vec::with_capacity(n);
            let mut bad = false;
            if attr.format == "u8x4" {
                section.for_each_chunk(4, |c| {
                    let j = [
                        u16::from(c[0]),
                        u16::from(c[1]),
                        u16::from(c[2]),
                        u16::from(c[3]),
                    ];
                    bad |= j.iter().any(|&v| v as usize >= max_joints);
                    joints.push(j);
                });
            } else {
                section.for_each_chunk(8, |c| {
                    let j = [rd_u16(c, 0), rd_u16(c, 2), rd_u16(c, 4), rd_u16(c, 6)];
                    bad |= j.iter().any(|&v| v as usize >= max_joints);
                    joints.push(j);
                });
            }
            if bad {
                return Err(format!("d3m: mesh {index} names a joint no skin has"));
            }
            joints
        }
        None => Vec::new(),
    };
    let weights: Vec<[f32; 4]> = match &mesh.weights {
        Some(attr) => {
            let section = stream(
                container,
                attr,
                n,
                &what("weights"),
                &["f32x4", "unorm16x4", "unorm8x4"],
            )?;
            let mut weights = Vec::with_capacity(n);
            let mut bad = false;
            match attr.format.as_str() {
                "f32x4" => section.for_each_chunk(16, |c| {
                    let w = [rd_f32(c, 0), rd_f32(c, 4), rd_f32(c, 8), rd_f32(c, 12)];
                    bad |= !finite(&w);
                    weights.push(w);
                }),
                "unorm16x4" => section.for_each_chunk(8, |c| {
                    weights.push([
                        f32::from(rd_u16(c, 0)) / 65535.0,
                        f32::from(rd_u16(c, 2)) / 65535.0,
                        f32::from(rd_u16(c, 4)) / 65535.0,
                        f32::from(rd_u16(c, 6)) / 65535.0,
                    ]);
                }),
                _ => section.for_each_chunk(4, |c| {
                    weights.push([
                        f32::from(c[0]) / 255.0,
                        f32::from(c[1]) / 255.0,
                        f32::from(c[2]) / 255.0,
                        f32::from(c[3]) / 255.0,
                    ]);
                }),
            }
            if bad {
                return Err(format!("d3m: mesh {index} weights are not finite"));
            }
            weights
        }
        None => Vec::new(),
    };
    if joints.is_empty() != weights.is_empty() {
        return Err(format!("d3m: mesh {index} needs both joints and weights"));
    }
    let index_section = stream(
        container,
        &mesh.index,
        mesh.indices,
        &what("indices"),
        &["u16", "u32"],
    )?;
    let mut indices = Vec::with_capacity(mesh.indices);
    let mut bad_index = None;
    if mesh.index.format == "u16" {
        index_section.for_each_chunk(2, |c| {
            let value = u32::from(u16::from_le_bytes([c[0], c[1]]));
            if bad_index.is_none() && value as usize >= n {
                bad_index = Some(value);
            }
            indices.push(value);
        });
    } else {
        index_section.for_each_chunk(4, |c| {
            let value = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if bad_index.is_none() && value as usize >= n {
                bad_index = Some(value);
            }
            indices.push(value);
        });
    }
    if let Some(bad) = bad_index {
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
        uvs_lightmap: Vec::new(),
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
        lightmap: None,
        lightmap_strength: 1.0,
        lightmap_scale: 1.0,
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
                Some(section_index) => {
                    let expected = skin
                        .joints
                        .len()
                        .checked_mul(64)
                        .ok_or_else(|| format!("d3m: skin {index} is too large"))?;
                    let section = container
                        .decode(section_index as usize, expected)
                        .map_err(|error| format!("{error} (skin {index})"))?;
                    let mut matrices = Vec::with_capacity(skin.joints.len());
                    let mut bad = false;
                    section.for_each_chunk(64, |c| {
                        let mut floats = [0f32; 16];
                        for (i, value) in floats.iter_mut().enumerate() {
                            *value = rd_f32(c, i * 4);
                        }
                        bad |= !finite(&floats);
                        matrices.push(Mat4::from_cols_array(&floats));
                    });
                    if bad {
                        return Err(format!("d3m: skin {index} has a non-finite matrix"));
                    }
                    matrices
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
            let expected = n
                .checked_mul(4)
                .ok_or_else(|| bad("has too many key times"))?;
            let section = container
                .decode(channel.times as usize, expected)
                .map_err(|error| format!("{error} (clip '{}' times)", clip.name))?;
            let mut times = Vec::with_capacity(n);
            section.for_each_chunk(4, |c| {
                times.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            });
            entry.insert(times)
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
    let floats_per_key = per_key * comps;
    let key_bytes = floats_per_key * 4;
    let expected = n
        .checked_mul(key_bytes)
        .ok_or_else(|| bad("has too many key values"))?;
    let section = container
        .decode(channel.values as usize, expected)
        .map_err(|error| format!("{error} (clip '{}' values)", clip.name))?;
    let mut keys = Vec::with_capacity(n);
    let mut key_index = 0usize;
    let mut bad_value = false;
    section.for_each_chunk(key_bytes, |c| {
        let mut floats = [0f32; 12];
        for (i, value) in floats.iter_mut().enumerate().take(floats_per_key) {
            let v = rd_f32(c, i * 4);
            bad_value |= !v.is_finite();
            *value = v;
        }
        let vec4 = |at: usize| -> [f32; 4] {
            let mut v = [0.0; 4];
            v[..comps].copy_from_slice(&floats[at..at + comps]);
            v
        };
        let time = times[key_index];
        keys.push(if per_key == 3 {
            Key {
                time,
                in_tangent: vec4(0),
                value: vec4(comps),
                out_tangent: vec4(2 * comps),
            }
        } else {
            Key {
                time,
                value: vec4(0),
                in_tangent: [0.0; 4],
                out_tangent: [0.0; 4],
            }
        });
        key_index += 1;
    });
    if bad_value {
        return Err(bad("has a non-finite value"));
    }
    Ok(Channel {
        node: channel.node,
        target,
        interpolation,
        keys,
    })
}
