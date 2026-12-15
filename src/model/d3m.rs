//! `.d3m` (Dream 3D Model), version 1.
//!
//! A `.d3m` file is one self-contained model: geometry, materials, embedded
//! images, a node tree, skins and animation clips. The layout is a JSON
//! manifest followed by a table of aligned binary sections. Geometry stays in
//! tightly packed arrays that map directly to [`Mesh`], so loading does not
//! walk per-vertex object graphs.
//!
//! ```text
//! "D3M1"               4 bytes magic
//! version               u16
//! flags                 u16 (must be 0 in v1)
//! manifest length       u32
//! manifest              UTF-8 JSON
//! section count         u32
//! section table         count * 16 bytes
//! payload               aligned section bytes
//! ```
//!
//! A section table entry is `tag[4], offset u32, length u32, count u32,
//! reserved u32`. Offsets are absolute and 4-byte aligned. Tags are four
//! printable ASCII bytes and must be unique.
//!
//! Mesh `i` uses the sections `P<i:03>` positions (`f32x3`), `N<i:03>`
//! normals (`f32x3`), `U<i:03>` UV0 (`f32x2`), `S<i:03>` UV1 (`f32x2`),
//! `T<i:03>` tangents (`f32x4`), `J<i:03>` joints (`u16x4`), `W<i:03>`
//! weights (`f32x4`) and `I<i:03>` indices (`u32`). A missing optional section
//! means the attribute is absent. Materials name image sections (`IMG0`, ...)
//! that hold PNG or JPEG bytes.
//!
//! The format is deliberately smaller than glTF at runtime: no JSON node
//! extensions, no URI resolution, no accessor indirection, and no external
//! sidecar files. Import tools convert other formats into this one.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};

use super::anim::{AnimClip, Channel, Interpolation, Key, Target};
use super::{AlphaMode, Material, Mesh, Model, Node, Skin, TexelFilter, TextureRef, Wrap};

const MAGIC: &[u8; 4] = b"D3M1";
const VERSION: u16 = 1;
const HEADER_LEN: usize = 12;
const TABLE_ENTRY: usize = 16;
const MAX_MANIFEST: usize = 8 * 1024 * 1024;
const MAX_VERTICES: usize = 16_000_000;
const MAX_INDICES: usize = 48_000_000;
const MAX_SECTIONS: usize = 65_536;
const MAX_MESHES: usize = 1_000;

impl Model {
    /// Loads a `.d3m` model from bytes. See the module documentation for the
    /// container layout.
    pub fn load_d3m(bytes: &[u8]) -> Result<Arc<Self>, String> {
        load(bytes).map(Arc::new)
    }

    /// Loads a `.d3m` model from a file.
    pub fn load_d3m_file(path: impl AsRef<std::path::Path>) -> Result<Arc<Self>, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|error| format!("d3m: cannot read {}: {error}", path.display()))?;
        Self::load_d3m(&bytes)
    }
}

#[derive(serde::Deserialize)]
struct Manifest {
    format: u32,
    name: String,
    #[serde(default)]
    materials: Vec<ManifestMaterial>,
    #[serde(default)]
    meshes: Vec<ManifestMesh>,
    #[serde(default)]
    nodes: Vec<ManifestNode>,
    #[serde(default)]
    skins: Vec<ManifestSkin>,
    #[serde(default)]
    clips: Vec<ManifestClip>,
}

#[derive(serde::Deserialize)]
struct ManifestMaterial {
    #[serde(default)]
    name: String,
    #[serde(default = "white")]
    base_color: [f32; 4],
    #[serde(default)]
    metallic: f32,
    #[serde(default = "one")]
    roughness: f32,
    #[serde(default)]
    emissive: [f32; 3],
    #[serde(default = "one")]
    emissive_strength: f32,
    #[serde(default)]
    double_sided: bool,
    #[serde(default)]
    base_color_texture: Option<String>,
    #[serde(default)]
    metallic_roughness_texture: Option<String>,
    #[serde(default)]
    normal_texture: Option<String>,
    #[serde(default = "one")]
    normal_scale: f32,
    #[serde(default)]
    occlusion_texture: Option<String>,
    #[serde(default = "one")]
    occlusion_strength: f32,
    #[serde(default)]
    emissive_texture: Option<String>,
    #[serde(default = "opaque")]
    alpha_mode: String,
    #[serde(default = "half")]
    alpha_cutoff: f32,
}

#[derive(serde::Deserialize)]
struct ManifestMesh {
    #[serde(default)]
    name: String,
    material: usize,
    #[serde(default)]
    node: Option<usize>,
    vertices: usize,
    indices: usize,
    #[serde(default)]
    normals: bool,
    #[serde(default)]
    uvs: bool,
    #[serde(default)]
    uvs1: bool,
    #[serde(default)]
    tangents: bool,
    #[serde(default)]
    joints: bool,
    #[serde(default)]
    weights: bool,
}

#[derive(serde::Deserialize)]
struct ManifestNode {
    #[serde(default)]
    name: String,
    #[serde(default)]
    translation: [f32; 3],
    #[serde(default = "identity_rotation")]
    rotation: [f32; 4],
    #[serde(default = "one3")]
    scale: [f32; 3],
    #[serde(default)]
    children: Vec<usize>,
}

#[derive(serde::Deserialize)]
struct ManifestSkin {
    joints: Vec<usize>,
    inverse_bind_section: Option<String>,
}

#[derive(serde::Deserialize)]
struct ManifestClip {
    name: String,
    duration: f32,
    #[serde(default)]
    channels: Vec<ManifestChannel>,
}

#[derive(serde::Deserialize)]
struct ManifestChannel {
    node: usize,
    target: String,
    #[serde(default = "linear")]
    interpolation: String,
    times_section: String,
    values_section: String,
}

fn white() -> [f32; 4] {
    [1.0; 4]
}
fn one() -> f32 {
    1.0
}
fn half() -> f32 {
    0.5
}
fn one3() -> [f32; 3] {
    [1.0; 3]
}
fn identity_rotation() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}
fn opaque() -> String {
    "opaque".to_string()
}
fn linear() -> String {
    "linear".to_string()
}

fn load(bytes: &[u8]) -> Result<Model, String> {
    if bytes.len() < HEADER_LEN {
        return Err("d3m: file is too short for a header".to_string());
    }
    if &bytes[..4] != MAGIC {
        return Err("d3m: bad magic (expected D3M1)".to_string());
    }
    let version = u16(bytes, 4)?;
    if version != VERSION {
        return Err(format!("d3m: unsupported version {version}"));
    }
    let flags = u16(bytes, 6)?;
    if flags != 0 {
        return Err(format!("d3m: unsupported flags 0x{flags:04x}"));
    }
    let manifest_len = u32(bytes, 8)? as usize;
    if manifest_len > MAX_MANIFEST {
        return Err(format!("d3m: manifest is too large ({manifest_len} bytes)"));
    }
    let manifest_end = HEADER_LEN
        .checked_add(manifest_len)
        .ok_or_else(|| "d3m: manifest length overflow".to_string())?;
    if manifest_end > bytes.len() {
        return Err("d3m: manifest is truncated".to_string());
    }
    let manifest: Manifest = serde_json::from_slice(&bytes[HEADER_LEN..manifest_end])
        .map_err(|error| format!("d3m: manifest is not valid JSON: {error}"))?;
    if manifest.format != VERSION as u32 {
        return Err(format!(
            "d3m: manifest format {} does not match version {VERSION}",
            manifest.format
        ));
    }
    if manifest.name.trim().is_empty() || manifest.name.len() > 256 {
        return Err("d3m: model name must be 1-256 characters".to_string());
    }
    if manifest.meshes.len() > MAX_MESHES {
        return Err(format!("d3m: too many meshes ({})", manifest.meshes.len()));
    }

    let (sections, payload_start) = read_sections(bytes, manifest_end)?;
    if payload_start > bytes.len() {
        return Err("d3m: section table runs past the file".to_string());
    }

    let nodes = read_nodes(&manifest.nodes)?;
    let mut model = Model::default();
    model.nodes = nodes;
    model.roots = roots(&model.nodes)?;

    let mut images: HashMap<String, crate::texture::DecodedTexture> = HashMap::new();
    for material in &manifest.materials {
        model
            .materials
            .push(read_material(material, &sections, &mut images)?);
    }

    for (index, source) in manifest.meshes.iter().enumerate() {
        if source.material >= model.materials.len() {
            return Err(format!("d3m: mesh {index} material is out of range"));
        }
        if let Some(node) = source.node
            && node >= model.nodes.len()
        {
            return Err(format!("d3m: mesh {index} node {node} is out of range"));
        }
        model.meshes.push(read_mesh(index, source, &sections)?);
    }

    for (index, source) in manifest.skins.iter().enumerate() {
        let mut skin = Skin {
            joints: source.joints.clone(),
            inverse_binds: Vec::new(),
        };
        for &joint in &skin.joints {
            if joint >= model.nodes.len() {
                return Err(format!("d3m: skin {index} joint {joint} is out of range"));
            }
        }
        let tag = source
            .inverse_bind_section
            .clone()
            .unwrap_or_else(|| format!("IBM{index:03}"));
        if let Some(data) = sections.get(&tag) {
            skin.inverse_binds = read_f32_arrays::<16>(data, skin.joints.len(), &tag)?
                .into_iter()
                .map(|matrix| Mat4::from_cols_array(&matrix))
                .collect();
            for matrix in &skin.inverse_binds {
                if !matrix.to_cols_array().iter().all(|value| value.is_finite()) {
                    return Err(format!("d3m: section {tag} has a non-finite matrix"));
                }
            }
        } else {
            skin.inverse_binds = vec![Mat4::IDENTITY; skin.joints.len()];
        }
        model.skins.push(skin);
    }

    for source in &manifest.clips {
        model
            .clips
            .push(read_clip(source, &model.nodes, &sections)?);
    }

    // A texture tag must name a real section; fail before the renderer can.
    for material in &manifest.materials {
        for tag in [
            &material.base_color_texture,
            &material.metallic_roughness_texture,
            &material.normal_texture,
            &material.occlusion_texture,
            &material.emissive_texture,
        ]
        .into_iter()
        .flatten()
        {
            if !sections.contains_key(tag) {
                return Err(format!("d3m: material image section '{tag}' is missing"));
            }
        }
    }

    Ok(model)
}

fn read_sections(
    bytes: &[u8],
    manifest_end: usize,
) -> Result<(HashMap<String, &[u8]>, usize), String> {
    if manifest_end + 4 > bytes.len() {
        return Err("d3m: section count is missing".to_string());
    }
    let count = u32(bytes, manifest_end)? as usize;
    if count > MAX_SECTIONS {
        return Err(format!("d3m: too many sections ({count})"));
    }
    let table_start = manifest_end + 4;
    let table_end = table_start
        .checked_add(count * TABLE_ENTRY)
        .ok_or_else(|| "d3m: section table size overflow".to_string())?;
    if table_end > bytes.len() {
        return Err("d3m: section table is truncated".to_string());
    }

    let mut sections: HashMap<String, &[u8]> = HashMap::with_capacity(count);
    let mut ranges: Vec<(usize, usize, String)> = Vec::with_capacity(count);
    let mut tags = HashSet::with_capacity(count);
    for index in 0..count {
        let base = table_start + index * TABLE_ENTRY;
        let tag_bytes = &bytes[base..base + 4];
        if !tag_bytes.iter().all(|byte| byte.is_ascii_graphic()) {
            return Err("d3m: section tag is not four printable ASCII bytes".to_string());
        }
        let tag = std::str::from_utf8(tag_bytes)
            .map_err(|_| "d3m: section tag is not UTF-8".to_string())?
            .to_string();
        if !tags.insert(tag.clone()) {
            return Err(format!("d3m: duplicate section tag '{tag}'"));
        }
        let offset = u32(bytes, base + 4)? as usize;
        let length = u32(bytes, base + 8)? as usize;
        let reserved = u32(bytes, base + 12)?;
        if reserved != 0 {
            return Err(format!("d3m: section '{tag}' has a reserved value"));
        }
        if !offset.is_multiple_of(4) {
            return Err(format!("d3m: section '{tag}' is not 4-byte aligned"));
        }
        let end = offset
            .checked_add(length)
            .ok_or_else(|| format!("d3m: section '{tag}' length overflow"))?;
        if offset < table_end || end > bytes.len() {
            return Err(format!("d3m: section '{tag}' is outside the payload"));
        }
        ranges.push((offset, end, tag.clone()));
        sections.insert(tag, &bytes[offset..end]);
    }

    ranges.sort_unstable_by_key(|range| range.0);
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(format!(
                "d3m: sections '{}' and '{}' overlap",
                pair[0].2, pair[1].2
            ));
        }
    }

    Ok((sections, table_end))
}

fn read_nodes(sources: &[ManifestNode]) -> Result<Vec<Node>, String> {
    let mut nodes = Vec::with_capacity(sources.len());
    for (index, source) in sources.iter().enumerate() {
        if source.name.len() > 256 {
            return Err(format!("d3m: node {index} name is too long"));
        }
        let rotation = Quat::from_array(source.rotation);
        if !rotation.is_finite() || rotation.length_squared() < 1e-12 {
            return Err(format!("d3m: node {index} has an invalid rotation"));
        }
        for &child in &source.children {
            if child >= sources.len() {
                return Err(format!("d3m: node {index} child {child} is out of range"));
            }
        }
        nodes.push(Node {
            name: source.name.clone(),
            translation: Vec3::from(source.translation),
            rotation: rotation.normalize(),
            scale: Vec3::from(source.scale),
            children: source.children.clone(),
            mesh: None,
            skin: None,
        });
    }
    Ok(nodes)
}

/// Roots are nodes no other node names as a child. Every node must be reached
/// from a root; a node outside every root is part of a cycle.
fn roots(nodes: &[Node]) -> Result<Vec<usize>, String> {
    let mut has_parent = vec![false; nodes.len()];
    for node in nodes {
        for &child in &node.children {
            if has_parent[child] {
                return Err(format!("d3m: node {child} has more than one parent"));
            }
            has_parent[child] = true;
        }
    }
    let roots: Vec<usize> = (0..nodes.len())
        .filter(|&index| !has_parent[index])
        .collect();
    if !nodes.is_empty() && roots.is_empty() {
        return Err("d3m: the node graph has no root (cycle)".to_string());
    }

    // Walk from the roots and reject nodes that were never reached.
    let mut seen = vec![false; nodes.len()];
    let mut stack = roots.clone();
    while let Some(index) = stack.pop() {
        if seen[index] {
            return Err(format!("d3m: node {index} is reachable twice"));
        }
        seen[index] = true;
        stack.extend(nodes[index].children.iter().copied());
    }
    if let Some(index) = seen.iter().position(|seen| !seen) {
        return Err(format!("d3m: node {index} is part of a cycle"));
    }
    Ok(roots)
}

fn read_material(
    source: &ManifestMaterial,
    sections: &HashMap<String, &[u8]>,
    images: &mut HashMap<String, crate::texture::DecodedTexture>,
) -> Result<Material, String> {
    let mut material = Material {
        name: source.name.clone(),
        base_color: source.base_color,
        metallic_factor: source.metallic,
        roughness_factor: source.roughness,
        emissive_factor: source.emissive,
        emissive_strength: source.emissive_strength,
        double_sided: source.double_sided,
        normal_scale: source.normal_scale,
        occlusion_strength: source.occlusion_strength,
        alpha_mode: match source.alpha_mode.as_str() {
            "opaque" => AlphaMode::Opaque,
            "mask" => AlphaMode::Mask,
            "blend" => AlphaMode::Blend,
            other => {
                return Err(format!(
                    "d3m: material '{}' has unknown alpha mode '{other}'",
                    source.name
                ));
            }
        },
        alpha_cutoff: source.alpha_cutoff,
        ..Material::default()
    };

    material.base_color_texture = texture(source.base_color_texture.as_deref(), sections, images)?;
    material.base_color_map = material.base_color_texture.clone().map(texture_ref);
    material.metallic_roughness_texture = texture(
        source.metallic_roughness_texture.as_deref(),
        sections,
        images,
    )?
    .map(texture_ref);
    material.normal_texture =
        texture(source.normal_texture.as_deref(), sections, images)?.map(texture_ref);
    material.occlusion_texture =
        texture(source.occlusion_texture.as_deref(), sections, images)?.map(texture_ref);
    material.emissive_texture =
        texture(source.emissive_texture.as_deref(), sections, images)?.map(texture_ref);
    Ok(material)
}

fn texture(
    tag: Option<&str>,
    sections: &HashMap<String, &[u8]>,
    images: &mut HashMap<String, crate::texture::DecodedTexture>,
) -> Result<Option<crate::texture::DecodedTexture>, String> {
    let Some(tag) = tag else {
        return Ok(None);
    };
    if let Some(texture) = images.get(tag) {
        return Ok(Some(texture.clone()));
    }
    let bytes = sections
        .get(tag)
        .ok_or_else(|| format!("d3m: image section '{tag}' is missing"))?;
    let texture = crate::texture::decode_rgba8(bytes)
        .map_err(|error| format!("d3m: image section '{tag}': {error}"))?;
    images.insert(tag.to_string(), texture.clone());
    Ok(Some(texture))
}

fn texture_ref(texture: crate::texture::DecodedTexture) -> TextureRef {
    TextureRef {
        texture,
        tex_coord: 0,
        transform: None,
        wrap_s: Wrap::Repeat,
        wrap_t: Wrap::Repeat,
        mag_filter: TexelFilter::Linear,
        min_filter: TexelFilter::Linear,
    }
}

fn read_mesh(
    index: usize,
    source: &ManifestMesh,
    sections: &HashMap<String, &[u8]>,
) -> Result<Mesh, String> {
    if source.vertices == 0 || source.vertices > MAX_VERTICES {
        return Err(format!(
            "d3m: mesh {index} has an invalid vertex count ({})",
            source.vertices
        ));
    }
    if source.indices > MAX_INDICES || !source.indices.is_multiple_of(3) {
        return Err(format!(
            "d3m: mesh {index} has an invalid index count ({})",
            source.indices
        ));
    }
    let tag = |prefix: &str| format!("{prefix}{index:03}");
    let positions = read_f32_arrays::<3>(
        section(sections, &tag("P"), "positions")?,
        source.vertices,
        &tag("P"),
    )?;
    if positions
        .iter()
        .any(|position| !position.iter().all(|value| value.is_finite()))
    {
        return Err(format!("d3m: mesh {index} has a non-finite position"));
    }

    let normals = if source.normals {
        Some(read_f32_arrays::<3>(
            section(sections, &tag("N"), "normals")?,
            source.vertices,
            &tag("N"),
        )?)
    } else {
        None
    };
    let uvs = if source.uvs {
        Some(read_f32_arrays::<2>(
            section(sections, &tag("U"), "UVs")?,
            source.vertices,
            &tag("U"),
        )?)
    } else {
        None
    };
    let uvs1 = if source.uvs1 {
        Some(read_f32_arrays::<2>(
            section(sections, &tag("S"), "UV1")?,
            source.vertices,
            &tag("S"),
        )?)
    } else {
        None
    };
    let tangents = if source.tangents {
        Some(read_f32_arrays::<4>(
            section(sections, &tag("T"), "tangents")?,
            source.vertices,
            &tag("T"),
        )?)
    } else {
        None
    };
    let joints = if source.joints {
        Some(read_u16_arrays(
            section(sections, &tag("J"), "joints")?,
            source.vertices,
            &tag("J"),
        )?)
    } else {
        None
    };
    let weights = if source.weights {
        Some(read_f32_arrays::<4>(
            section(sections, &tag("W"), "weights")?,
            source.vertices,
            &tag("W"),
        )?)
    } else {
        None
    };
    let indices = read_u32s(
        section(sections, &tag("I"), "indices")?,
        source.indices,
        &tag("I"),
    )?;
    if let Some(bad) = indices
        .iter()
        .find(|&&vertex| vertex as usize >= source.vertices)
    {
        return Err(format!(
            "d3m: mesh {index} index {bad} is outside {} vertices",
            source.vertices
        ));
    }

    Ok(Mesh {
        name: source.name.clone(),
        positions,
        normals: normals.unwrap_or_default(),
        uvs: uvs.unwrap_or_default(),
        uvs1: uvs1.unwrap_or_default(),
        tangents: tangents.unwrap_or_default(),
        joints: joints.unwrap_or_default(),
        weights: weights.unwrap_or_default(),
        indices,
        material: source.material,
        node: source.node,
    })
}

fn read_clip(
    source: &ManifestClip,
    nodes: &[Node],
    sections: &HashMap<String, &[u8]>,
) -> Result<AnimClip, String> {
    if !source.duration.is_finite() || source.duration <= 0.0 {
        return Err(format!(
            "d3m: clip '{}' has an invalid duration",
            source.name
        ));
    }
    let mut channels = Vec::with_capacity(source.channels.len());
    for channel in &source.channels {
        if channel.node >= nodes.len() {
            return Err(format!(
                "d3m: clip '{}' channel node {} is out of range",
                source.name, channel.node
            ));
        }
        let target = match channel.target.as_str() {
            "translation" => Target::Translation,
            "rotation" => Target::Rotation,
            "scale" => Target::Scale,
            other => {
                return Err(format!(
                    "d3m: clip '{}' has unknown channel target '{other}'",
                    source.name
                ));
            }
        };
        let interpolation = match channel.interpolation.as_str() {
            "linear" => Interpolation::Linear,
            "step" => Interpolation::Step,
            "cubic" => {
                return Err(format!(
                    "d3m: clip '{}' uses cubic keys, which v1 does not store",
                    source.name
                ));
            }
            other => {
                return Err(format!(
                    "d3m: clip '{}' has unknown interpolation '{other}'",
                    source.name
                ));
            }
        };
        let times = read_scalars(
            section(sections, &channel.times_section, "clip times")?,
            &channel.times_section,
        )?;
        let values = read_f32_arrays::<4>(
            section(sections, &channel.values_section, "clip values")?,
            times.len(),
            &channel.values_section,
        )?;
        if times.is_empty() {
            return Err(format!(
                "d3m: clip '{}' has a channel with no keys",
                source.name
            ));
        }
        if times.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err(format!(
                "d3m: clip '{}' has unsorted key times",
                source.name
            ));
        }
        if times[0] < 0.0 || times[times.len() - 1] > source.duration + 1e-4 {
            return Err(format!(
                "d3m: clip '{}' keys fall outside its duration",
                source.name
            ));
        }
        let keys = times
            .into_iter()
            .zip(values)
            .map(|(time, value)| Key {
                time,
                value,
                in_tangent: [0.0; 4],
                out_tangent: [0.0; 4],
            })
            .collect();
        channels.push(Channel {
            node: channel.node,
            target,
            interpolation,
            keys,
        });
    }
    Ok(AnimClip {
        name: source.name.clone(),
        duration: source.duration,
        channels,
    })
}

fn section<'a>(
    sections: &'a HashMap<String, &'a [u8]>,
    tag: &str,
    what: &str,
) -> Result<&'a [u8], String> {
    sections
        .get(tag)
        .copied()
        .ok_or_else(|| format!("d3m: {what} section '{tag}' is missing"))
}

fn read_f32_arrays<const N: usize>(
    bytes: &[u8],
    count: usize,
    tag: &str,
) -> Result<Vec<[f32; N]>, String> {
    let expected = count
        .checked_mul(N * 4)
        .ok_or_else(|| format!("d3m: section '{tag}' size overflow"))?;
    if bytes.len() != expected {
        return Err(format!(
            "d3m: section '{tag}' has {} bytes, expected {expected}",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(N * 4)
        .map(|chunk| {
            std::array::from_fn(|index| {
                let start = index * 4;
                f32::from_le_bytes([
                    chunk[start],
                    chunk[start + 1],
                    chunk[start + 2],
                    chunk[start + 3],
                ])
            })
        })
        .collect())
}

fn read_u16_arrays(bytes: &[u8], count: usize, tag: &str) -> Result<Vec<[u16; 4]>, String> {
    let expected = count
        .checked_mul(8)
        .ok_or_else(|| format!("d3m: section '{tag}' size overflow"))?;
    if bytes.len() != expected {
        return Err(format!(
            "d3m: section '{tag}' has {} bytes, expected {expected}",
            bytes.len()
        ));
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| {
            std::array::from_fn(|index| {
                let start = index * 2;
                u16::from_le_bytes([chunk[start], chunk[start + 1]])
            })
        })
        .collect())
}

fn read_u32s(bytes: &[u8], count: usize, tag: &str) -> Result<Vec<u32>, String> {
    let expected = count
        .checked_mul(4)
        .ok_or_else(|| format!("d3m: section '{tag}' size overflow"))?;
    if bytes.len() != expected {
        return Err(format!(
            "d3m: section '{tag}' has {} bytes, expected {expected}",
            bytes.len()
        ));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect())
}

fn read_scalars(bytes: &[u8], tag: &str) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("d3m: section '{tag}' is not a f32 array"));
    }
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    if values
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(format!("d3m: section '{tag}' has an invalid key time"));
    }
    Ok(values)
}

fn u16(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| "d3m: offset overflow".to_string())?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| "d3m: truncated integer".to_string())?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| "d3m: offset overflow".to_string())?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| "d3m: truncated integer".to_string())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_f32(out: &mut Vec<u8>, values: &[f32]) {
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }

    fn build(manifest: &str, sections: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let manifest = manifest.as_bytes();
        let table_start = HEADER_LEN + manifest.len();
        let payload_start = table_start + 4 + sections.len() * TABLE_ENTRY;
        let mut payload = Vec::new();
        let mut entries = Vec::new();
        for (tag, data) in sections {
            while !(payload_start + payload.len()).is_multiple_of(4) {
                payload.push(0);
            }
            let offset = payload_start + payload.len();
            entries.push((*tag, offset, data.len()));
            payload.extend_from_slice(data);
        }

        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(manifest.len() as u32).to_le_bytes());
        out.extend_from_slice(manifest);
        out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        for (tag, offset, len) in entries {
            let mut tag_bytes = [0u8; 4];
            tag_bytes.copy_from_slice(tag.as_bytes());
            out.extend_from_slice(&tag_bytes);
            out.extend_from_slice(&(offset as u32).to_le_bytes());
            out.extend_from_slice(&(len as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out.extend_from_slice(&payload);
        out
    }

    const TRIANGLE: &str = r#"{
        "format": 1,
        "name": "triangle",
        "materials": [{
            "name": "red",
            "base_color": [1.0, 0.0, 0.0, 1.0],
            "roughness": 0.5
        }],
        "meshes": [{
            "name": "triangle",
            "material": 0,
            "node": 0,
            "vertices": 3,
            "indices": 3,
            "normals": true,
            "uvs": true
        }],
        "nodes": [{
            "name": "root",
            "children": []
        }]
    }"#;

    fn triangle_sections() -> Vec<(&'static str, Vec<u8>)> {
        let mut positions = Vec::new();
        put_f32(
            &mut positions,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        let mut normals = Vec::new();
        put_f32(&mut normals, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        let mut uvs = Vec::new();
        put_f32(&mut uvs, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        let mut indices = Vec::new();
        for index in [0u32, 1, 2] {
            indices.extend_from_slice(&index.to_le_bytes());
        }
        vec![
            ("P000", positions),
            ("N000", normals),
            ("U000", uvs),
            ("I000", indices),
        ]
    }

    #[test]
    fn loads_static_mesh() {
        let file = build(TRIANGLE, &triangle_sections());
        let model = Model::load_d3m(&file).expect("load d3m");
        assert_eq!(model.meshes.len(), 1);
        assert_eq!(model.materials.len(), 1);
        assert_eq!(model.nodes.len(), 1);
        let mesh = &model.meshes[0];
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.normals.len(), 3);
        assert_eq!(mesh.uvs.len(), 3);
        assert_eq!(mesh.node, Some(0));
        assert_eq!(model.materials[0].base_color, [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn loads_embedded_texture() {
        let png = crate::png::encode(1, 1, &[255, 0, 0, 255]);
        let manifest = TRIANGLE.replace(
            "\"roughness\": 0.5",
            "\"roughness\": 0.5, \"base_color_texture\": \"IMG0\"",
        );
        let mut sections = triangle_sections();
        sections.push(("IMG0", png));
        let model = Model::load_d3m(&build(&manifest, &sections)).expect("load d3m");
        let texture = model.materials[0]
            .base_color_map
            .as_ref()
            .expect("base color texture");
        assert_eq!((texture.texture.width, texture.texture.height), (1, 1));
        assert_eq!(texture.texture.pixels, vec![255, 0, 0, 255]);
    }

    #[test]
    fn rejects_out_of_range_index() {
        let mut sections = triangle_sections();
        sections.retain(|(tag, _)| *tag != "I000");
        let mut indices = Vec::new();
        for index in [0u32, 1, 9] {
            indices.extend_from_slice(&index.to_le_bytes());
        }
        sections.push(("I000", indices));
        let error = Model::load_d3m(&build(TRIANGLE, &sections)).expect_err("bad index");
        assert!(error.contains("outside 3 vertices"), "{error}");
    }

    #[test]
    fn rejects_cycle() {
        let manifest = r#"{
            "format": 1,
            "name": "cycle",
            "nodes": [
                {"name": "a", "children": [1]},
                {"name": "b", "children": [0]}
            ]
        }"#;
        let error = Model::load_d3m(&build(manifest, &[])).expect_err("cycle");
        assert!(error.contains("cycle"), "{error}");
    }

    #[test]
    fn rejects_truncated_file() {
        let mut file = build(TRIANGLE, &triangle_sections());
        file.truncate(file.len() - 4);
        let error = Model::load_d3m(&file).expect_err("truncated");
        assert!(error.starts_with("d3m:"), "{error}");
    }

    #[test]
    fn loads_animation_clip() {
        let manifest = r#"{
            "format": 1,
            "name": "animated",
            "nodes": [{"name": "root"}],
            "clips": [{
                "name": "bob",
                "duration": 1.0,
                "channels": [{
                    "node": 0,
                    "target": "translation",
                    "interpolation": "linear",
                    "times_section": "T000",
                    "values_section": "V000"
                }]
            }]
        }"#;
        let mut times = Vec::new();
        put_f32(&mut times, &[0.0, 1.0]);
        let mut values = Vec::new();
        put_f32(&mut values, &[0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0]);
        let model = Model::load_d3m(&build(manifest, &[("T000", times), ("V000", values)]))
            .expect("load clip");
        assert_eq!(model.clips.len(), 1);
        assert_eq!(model.clips[0].name, "bob");
        assert_eq!(model.clips[0].channels[0].keys.len(), 2);
        assert_eq!(model.clips[0].channels[0].keys[1].value[1], 2.0);
    }
}
