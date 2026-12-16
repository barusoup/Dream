//! Mesh ordering for the GPU: triangles reordered for the post-transform
//! vertex cache (Forsyth's linear-speed algorithm), then vertices renumbered
//! in first-use order so vertex fetch walks memory forward. Both orders also
//! make neighbouring indices and vertices similar, which is what the
//! container's delta filter and compressor exploit.

const CACHE_SIZE: usize = 32;

fn vertex_score(cache_pos: i32, live: u32) -> f32 {
    if live == 0 {
        return -1.0;
    }
    let mut score = if cache_pos < 0 {
        0.0
    } else if cache_pos < 3 {
        // The last triangle's vertices: deliberately not favoured, so the
        // strip does not turn back on itself.
        0.75
    } else {
        let scale = 1.0 / (CACHE_SIZE - 3) as f32;
        (1.0 - (cache_pos - 3) as f32 * scale).max(0.0).powf(1.5)
    };
    // Bonus for vertices with few triangles left: finish them off.
    score += 2.0 / (live as f32).sqrt();
    score
}

/// Triangle order (same triangles, new order) for the vertex cache.
pub(super) fn vertex_cache(indices: &[u32], vertex_count: usize) -> Vec<u32> {
    let tri_count = indices.len() / 3;
    if tri_count == 0 {
        return indices.to_vec();
    }
    // Triangles per vertex, CSR.
    let mut start = vec![0u32; vertex_count + 1];
    for &v in indices {
        start[v as usize + 1] += 1;
    }
    for i in 0..vertex_count {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut adjacency = vec![0u32; indices.len()];
    for (t, tri) in indices.as_chunks::<3>().0.iter().enumerate() {
        for &v in tri {
            adjacency[fill[v as usize] as usize] = t as u32;
            fill[v as usize] += 1;
        }
    }
    let mut live: Vec<u32> = (0..vertex_count).map(|v| start[v + 1] - start[v]).collect();
    let mut cache_pos = vec![-1i32; vertex_count];
    let mut vscore: Vec<f32> = (0..vertex_count)
        .map(|v| vertex_score(-1, live[v]))
        .collect();
    let mut tscore: Vec<f32> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| tri.iter().map(|&v| vscore[v as usize]).sum())
        .collect();
    let mut added = vec![false; tri_count];
    // Reused cache buffers: the old code allocated two Vecs for every
    // triangle, which dominated optimisation time on large meshes.
    let mut cache: Vec<u32> = Vec::with_capacity(CACHE_SIZE + 3);
    let mut next: Vec<u32> = Vec::with_capacity(CACHE_SIZE + 3);
    let mut evicted: Vec<u32> = Vec::with_capacity(3);
    let mut out = Vec::with_capacity(indices.len());
    let mut best = (0..tri_count).max_by(|&a, &b| tscore[a].total_cmp(&tscore[b]));
    let mut scan = 0usize;
    while out.len() < indices.len() {
        let t = match best {
            Some(t) => t,
            None => {
                // Nothing in the cache touches a live triangle: take the
                // next unadded one in input order.
                while added[scan] {
                    scan += 1;
                }
                scan
            }
        };
        added[t] = true;
        let tri = [indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]];
        out.extend_from_slice(&tri);
        for &v in &tri {
            live[v as usize] -= 1;
        }
        // New cache: this triangle's vertices first, then the old order.
        next.clear();
        next.extend_from_slice(&tri);
        for &v in &cache {
            if !tri.contains(&v) {
                next.push(v);
            }
        }
        evicted.clear();
        if next.len() > CACHE_SIZE {
            evicted.extend(next.drain(CACHE_SIZE..));
        }
        for &v in &evicted {
            cache_pos[v as usize] = -1;
            vscore[v as usize] = vertex_score(-1, live[v as usize]);
        }
        for (pos, &v) in next.iter().enumerate() {
            cache_pos[v as usize] = pos as i32;
            vscore[v as usize] = vertex_score(pos as i32, live[v as usize]);
        }
        best = None;
        let mut best_score = f32::MIN;
        for &v in next.iter().chain(evicted.iter()) {
            let v = v as usize;
            for &tt in &adjacency[start[v] as usize..start[v + 1] as usize] {
                let tt = tt as usize;
                if added[tt] {
                    continue;
                }
                let s: f32 = indices[tt * 3..tt * 3 + 3]
                    .iter()
                    .map(|&w| vscore[w as usize])
                    .sum();
                tscore[tt] = s;
                if cache_pos[v] >= 0 && s > best_score {
                    best_score = s;
                    best = Some(tt);
                }
            }
        }
        std::mem::swap(&mut cache, &mut next);
    }
    out
}

/// Renumber vertices in first-use order. Rewrites `indices` and returns
/// `order` with `order[new] = old`; vertices no triangle uses are dropped.
pub(super) fn vertex_fetch(indices: &mut [u32], vertex_count: usize) -> Vec<u32> {
    let mut remap = vec![u32::MAX; vertex_count];
    let mut order = Vec::with_capacity(vertex_count);
    for index in indices.iter_mut() {
        let old = *index as usize;
        if remap[old] == u32::MAX {
            remap[old] = order.len() as u32;
            order.push(old as u32);
        }
        *index = remap[old];
    }
    order
}

/// Average cache misses per triangle of `indices` through a FIFO cache of
/// `size` entries (1.0 to 3.0; lower is better).
#[cfg(test)]
pub(super) fn acmr(indices: &[u32], size: usize) -> f32 {
    let mut fifo: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    let mut misses = 0;
    for &v in indices {
        if !fifo.contains(&v) {
            misses += 1;
            fifo.push_back(v);
            if fifo.len() > size {
                fifo.pop_front();
            }
        }
    }
    misses as f32 / (indices.len() / 3).max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shuffled grid: the worst case input order.
    fn shuffled_grid(n: u32) -> Vec<u32> {
        let mut tris = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let i = y * (n + 1) + x;
                tris.push([i, i + 1, i + n + 1]);
                tris.push([i + 1, i + n + 2, i + n + 1]);
            }
        }
        let mut seed = 99u32;
        for i in (1..tris.len()).rev() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            tris.swap(i, (seed as usize) % (i + 1));
        }
        tris.concat()
    }

    #[test]
    fn d3m_vertex_cache_order_cuts_misses_and_keeps_triangles() {
        let n = 40;
        let indices = shuffled_grid(n);
        let vertices = ((n + 1) * (n + 1)) as usize;
        let before = acmr(&indices, 16);
        let optimized = vertex_cache(&indices, vertices);
        let after = acmr(&optimized, 16);
        assert!(
            after < 0.8 && after < before / 2.0,
            "ACMR {before} -> {after}"
        );
        let mut a: Vec<[u32; 3]> = indices.as_chunks::<3>().0.to_vec();
        let mut b: Vec<[u32; 3]> = optimized.as_chunks::<3>().0.to_vec();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "same triangles, same winding");
    }

    #[test]
    fn d3m_vertex_fetch_renumbers_in_first_use_order() {
        let mut indices = vec![5, 2, 9, 2, 9, 7];
        let order = vertex_fetch(&mut indices, 10);
        assert_eq!(order, vec![5, 2, 9, 7]);
        assert_eq!(indices, vec![0, 1, 2, 1, 2, 3]);
    }
}
