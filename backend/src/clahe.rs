//! Pure-Rust 8x8 tile CLAHE with `clipLimit = 2.0`, matching the OpenCV
//! `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` preprocessing used
//! during Stage 2 training.
//!
//! Implementation notes:
//! - Per-tile histograms are clipped and the excess is redistributed evenly
//!   across all 256 bins (OpenCV's heuristic).
//! - The final lookup uses bilinear interpolation between neighbouring tile
//!   CDFs, again matching OpenCV, so the output does not show tile seams.

use image::GrayImage;

const TILES: usize = 8;
const BINS: usize = 256;

/// Apply CLAHE to an 8-bit grayscale image.
pub fn apply_clahe(gray: &GrayImage, clip_limit: f32) -> GrayImage {
    let (width, height) = gray.dimensions();
    if width == 0 || height == 0 {
        return gray.clone();
    }

    let w = width as usize;
    let h = height as usize;
    let pixels = gray.as_raw();

    // Tile index lookup for every column / row.
    let tile_x_of = |x: usize| (x * TILES / w).min(TILES - 1);
    let tile_y_of = |y: usize| (y * TILES / h).min(TILES - 1);

    // 1. Per-tile histograms.
    let mut histograms = vec![[0u32; BINS]; TILES * TILES];
    for y in 0..h {
        let ty = tile_y_of(y);
        for x in 0..w {
            let tx = tile_x_of(x);
            let value = pixels[y * w + x] as usize;
            histograms[ty * TILES + tx][value] += 1;
        }
    }

    // 2. Clip + redistribute, then build the per-tile LUT.
    let mut luts = vec![[0u8; BINS]; TILES * TILES];
    for ty in 0..TILES {
        for tx in 0..TILES {
            let idx = ty * TILES + tx;

            // Exact pixel count for this tile (tiles are not all the same size
            // when the image dimensions are not multiples of 8).
            let mut hist = histograms[idx];
            let tile_area = hist.iter().sum::<u32>().max(1);
            let limit = ((clip_limit.max(0.0) * tile_area as f32 / BINS as f32) as u32).max(1);
            let mut excess = 0u32;
            for bin in hist.iter_mut() {
                if *bin > limit {
                    excess += *bin - limit;
                    *bin = limit;
                }
            }

            let step = excess / BINS as u32;
            let remainder = excess % BINS as u32;
            for (i, bin) in hist.iter_mut().enumerate() {
                *bin += step;
                if (i as u32) < remainder {
                    *bin += 1;
                }
            }

            // CDF -> [0, 255].
            let mut cum = 0u32;
            let total = hist.iter().sum::<u32>().max(1);
            for (i, bin) in hist.iter().enumerate() {
                cum += *bin;
                let scaled = (cum as f32 * 255.0 / total as f32).round();
                luts[idx][i] = scaled.clamp(0.0, 255.0) as u8;
            }
        }
    }

    // 3. Bilinear interpolation between tile centres.
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let gy = (y as f32 + 0.5) * TILES as f32 / h as f32 - 0.5;
        let gy = gy.clamp(0.0, (TILES - 1) as f32);
        let y0 = gy.floor() as usize;
        let y1 = (y0 + 1).min(TILES - 1);
        let fy = gy - y0 as f32;

        for x in 0..w {
            let gx = (x as f32 + 0.5) * TILES as f32 / w as f32 - 0.5;
            let gx = gx.clamp(0.0, (TILES - 1) as f32);
            let x0 = gx.floor() as usize;
            let x1 = (x0 + 1).min(TILES - 1);
            let fx = gx - x0 as f32;

            let value = pixels[y * w + x] as usize;
            let top_left = luts[y0 * TILES + x0][value] as f32;
            let top_right = luts[y0 * TILES + x1][value] as f32;
            let bottom_left = luts[y1 * TILES + x0][value] as f32;
            let bottom_right = luts[y1 * TILES + x1][value] as f32;

            let top = top_left + (top_right - top_left) * fx;
            let bottom = bottom_left + (bottom_right - bottom_left) * fx;
            let blended = top + (bottom - top) * fy;

            out.push(blended.clamp(0.0, 255.0).round() as u8);
        }
    }

    match GrayImage::from_raw(width, height, out) {
        Some(result) => result,
        // Unreachable while `out.len() == w * h`, but copying beats panicking.
        None => gray.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn flat_image_stays_flat() {
        let image = GrayImage::from_pixel(64, 64, Luma([120]));
        let out = apply_clahe(&image, 2.0);
        assert_eq!(out.dimensions(), (64, 64));
        // A constant image has a degenerate histogram; output must remain finite
        // and uniform enough for the model contract.
        let first = out.as_raw()[0];
        assert!(out.as_raw().iter().all(|v| v.abs_diff(first) <= 1));
    }

    #[test]
    fn output_matches_input_dimensions_and_improves_contrast() {
        let mut image = GrayImage::new(128, 128);
        for y in 0..128 {
            for x in 0..128 {
                let v = if x < 64 { 80u8 } else { 170u8 };
                image.put_pixel(x, y, Luma([v]));
            }
        }
        let out = apply_clahe(&image, 2.0);
        assert_eq!(out.dimensions(), (128, 128));
        let left = out.get_pixel(10, 10)[0];
        let right = out.get_pixel(118, 118)[0];
        assert!(right > left);
    }
}
