//! Two-stage inference with exact tensor/preprocessing parity:
//!
//! Stage 1 — `yolo26n_hand.onnx`: 640x640 RGB detector + OOD guardrail.
//! Stage 2 — `bone_age_convnext.onnx`: 384x384 grayscale ConvNeXt regressor
//!           with ImageNet normalization, sex conditioning and h-flip TTA.

use image::imageops::FilterType;
use image::{DynamicImage, GrayImage};
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;

use crate::clahe::apply_clahe;
use crate::error::AppError;
use crate::models::Models;

const DETECT_SIZE: usize = 640;
const REG_SIZE: usize = 384;
const DETECT_CHANNELS: usize = 3;
const CONFIDENCE_THRESHOLD: f32 = 0.85;
const MIN_AREA_RATIO: f32 = 0.10;
const MAX_AREA_RATIO: f32 = 0.95;
const CLAHE_CLIP_LIMIT: f32 = 2.0;
const PADDING_RATIO: f32 = 0.05;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Plain result of a successful two-stage prediction.
#[derive(Debug, Clone)]
pub struct PredictResult {
    pub bone_age_months: f32,
    pub hand_bbox_norm: [f32; 4],
    pub hand_confidence: f32,
}

/// Run the complete pipeline on an already-decoded image.
pub fn predict(
    models: &Models,
    image: &DynamicImage,
    male: bool,
) -> Result<PredictResult, AppError> {
    let (hand, confidence) = detect_hand(models, image)?;

    let crop = crop_with_padding(image, &hand)?;
    let base = preprocess_regressor(&crop);
    let flipped = horizontal_flip(&base);

    let p1 = run_regressor(&models.stage2, &base, male)?;
    let p2 = run_regressor(&models.stage2, &flipped, male)?;

    let bone_age_months = 0.5 * (p1 + p2);
    if !bone_age_months.is_finite() {
        return Err(AppError::internal("regressor produced a non-finite value"));
    }

    let width = image.width().max(1) as f32;
    let height = image.height().max(1) as f32;
    let bbox_norm = [
        (hand.x1 / width).clamp(0.0, 1.0),
        (hand.y1 / height).clamp(0.0, 1.0),
        (hand.x2 / width).clamp(0.0, 1.0),
        (hand.y2 / height).clamp(0.0, 1.0),
    ];

    Ok(PredictResult {
        bone_age_months,
        hand_bbox_norm: bbox_norm,
        hand_confidence: confidence,
    })
}

#[derive(Debug, Clone, Copy)]
struct HandBox {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

impl HandBox {
    fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }
}

/// Stage 1: detect the hand and apply the OOD guardrail.
fn detect_hand(models: &Models, image: &DynamicImage) -> Result<(HandBox, f32), AppError> {
    let input = stage1_input(image);

    let mut session = models
        .stage1
        .lock()
        .map_err(|_| AppError::internal("stage 1 session lock poisoned"))?;

    let tensor = Tensor::from_array(([1usize, DETECT_CHANNELS, DETECT_SIZE, DETECT_SIZE], input))
        .map_err(|error| AppError::internal(format!("stage 1 tensor: {error}")))?;

    let outputs = session
        .run(ort::inputs!["images" => tensor])
        .map_err(|error| AppError::internal(format!("stage 1 run: {error}")))?;

    let value = outputs
        .get("output0")
        .ok_or_else(|| AppError::internal("stage 1 output0 missing"))?;
    let view = value
        .try_extract_array::<f32>()
        .map_err(|error| AppError::internal(format!("stage 1 output: {error}")))?;

    let shape = view.shape();
    if shape.len() != 3 || shape[0] != 1 || shape[1] != 5 || shape[2] == 0 {
        return Err(AppError::internal(format!(
            "unexpected stage 1 output shape {shape:?} (expected [1, 5, 8400])"
        )));
    }
    let anchors = shape[2];

    // argmax over the confidence channel.
    let mut best_idx = 0usize;
    let mut best_conf = f32::NEG_INFINITY;
    for index in 0..anchors {
        let conf = view[[0, 4, index]];
        if conf > best_conf {
            best_conf = conf;
            best_idx = index;
        }
    }

    let cx = view[[0, 0, best_idx]];
    let cy = view[[0, 1, best_idx]];
    let bw = view[[0, 2, best_idx]];
    let bh = view[[0, 3, best_idx]];

    let width_norm = bw / DETECT_SIZE as f32;
    let height_norm = bh / DETECT_SIZE as f32;
    let area_ratio = width_norm * height_norm;

    // Operational diagnostics only (no patient data).
    tracing::debug!(
        confidence = best_conf,
        area_ratio,
        cx,
        cy,
        bw,
        bh,
        anchors,
        "stage 1 detection"
    );

    if !best_conf.is_finite()
        || best_conf < CONFIDENCE_THRESHOLD
        || !(MIN_AREA_RATIO..=MAX_AREA_RATIO).contains(&area_ratio)
        || !(cx.is_finite() && cy.is_finite() && bw.is_finite() && bh.is_finite())
    {
        return Err(AppError::bad_request("No valid hand radiograph detected"));
    }

    let image_w = image.width().max(1) as f32;
    let image_h = image.height().max(1) as f32;
    let scale_x = image_w / DETECT_SIZE as f32;
    let scale_y = image_h / DETECT_SIZE as f32;

    let center_x = cx * scale_x;
    let center_y = cy * scale_y;
    let box_w = bw * scale_x;
    let box_h = bh * scale_y;

    let pad_x = box_w * PADDING_RATIO;
    let pad_y = box_h * PADDING_RATIO;

    let hand = HandBox {
        x1: (center_x - box_w / 2.0 - pad_x).clamp(0.0, image_w),
        y1: (center_y - box_h / 2.0 - pad_y).clamp(0.0, image_h),
        x2: (center_x + box_w / 2.0 + pad_x).clamp(0.0, image_w),
        y2: (center_y + box_h / 2.0 + pad_y).clamp(0.0, image_h),
    };

    Ok((hand, best_conf))
}

/// Stage 1 input: RGB, NCHW, `[0, 1]`, exactly 640x640.
fn stage1_input(image: &DynamicImage) -> Vec<f32> {
    let resized = image.resize_exact(DETECT_SIZE as u32, DETECT_SIZE as u32, FilterType::Triangle);
    let rgb = resized.to_rgb8();
    let plane = DETECT_SIZE * DETECT_SIZE;
    let mut out = vec![0.0f32; DETECT_CHANNELS * plane];

    for (index, pixel) in rgb.pixels().enumerate() {
        out[index] = f32::from(pixel[0]) / 255.0;
        out[plane + index] = f32::from(pixel[1]) / 255.0;
        out[2 * plane + index] = f32::from(pixel[2]) / 255.0;
    }

    out
}

fn crop_with_padding(image: &DynamicImage, hand: &HandBox) -> Result<DynamicImage, AppError> {
    let x = hand.x1.floor().max(0.0) as u32;
    let y = hand.y1.floor().max(0.0) as u32;
    let width = hand.width().floor().max(1.0) as u32;
    let height = hand.height().floor().max(1.0) as u32;

    if width < 8 || height < 8 {
        return Err(AppError::bad_request("No valid hand radiograph detected"));
    }

    let max_w = image.width().saturating_sub(x).max(1);
    let max_h = image.height().saturating_sub(y).max(1);

    Ok(image.crop_imm(x, y, width.min(max_w), height.min(max_h)))
}

/// Stage 2 preprocessing: grayscale -> CLAHE -> 384x384 -> ImageNet NCHW.
fn preprocess_regressor(crop: &DynamicImage) -> Array4<f32> {
    let grayscale: GrayImage = crop.to_luma8();
    let enhanced = apply_clahe(&grayscale, CLAHE_CLIP_LIMIT);
    let resized = image::imageops::resize(
        &enhanced,
        REG_SIZE as u32,
        REG_SIZE as u32,
        FilterType::Triangle,
    );

    let mut out = Array4::<f32>::zeros((1, 3, REG_SIZE, REG_SIZE));

    for (index, pixel) in resized.pixels().enumerate() {
        let row = index / REG_SIZE;
        let column = index % REG_SIZE;
        // Replicate the single luma channel across RGB, then ImageNet-normalize.
        for channel in 0..3 {
            let raw = f32::from(pixel[0]) / 255.0;
            let normalized = (raw - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel];
            out[(0, channel, row, column)] = normalized;
        }
    }

    out
}

/// Horizontal flip of an NCHW batch-of-one tensor (TTA).
fn horizontal_flip(input: &Array4<f32>) -> Array4<f32> {
    let mut flipped = input.clone();
    let width = input.shape()[3];
    for channel in 0..input.shape()[1] {
        for row in 0..input.shape()[2] {
            for column in 0..width {
                flipped[(0, channel, row, column)] = input[(0, channel, row, width - 1 - column)];
            }
        }
    }
    flipped
}

fn run_regressor(
    session: &std::sync::Mutex<Session>,
    image: &Array4<f32>,
    male: bool,
) -> Result<f32, AppError> {
    let image_tensor = Tensor::from_array(image.clone())
        .map_err(|error| AppError::internal(format!("stage 2 image tensor: {error}")))?;
    let sex_tensor = Tensor::from_array(([1usize, 1usize], vec![if male { 1.0f32 } else { 0.0 }]))
        .map_err(|error| AppError::internal(format!("stage 2 sex tensor: {error}")))?;

    let mut guard = session
        .lock()
        .map_err(|_| AppError::internal("stage 2 session lock poisoned"))?;

    let outputs = guard
        .run(ort::inputs!["image" => image_tensor, "sex" => sex_tensor])
        .map_err(|error| AppError::internal(format!("stage 2 run: {error}")))?;

    let value = outputs
        .get("bone_age_months")
        .ok_or_else(|| AppError::internal("stage 2 bone_age_months output missing"))?;

    let months = value
        .try_extract_scalar::<f32>()
        .map_err(|error| AppError::internal(format!("stage 2 output: {error}")))?;

    if !months.is_finite() {
        return Err(AppError::internal("stage 2 output is not finite"));
    }

    Ok(months)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn stage1_input_matches_contract() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(1000, 800, Rgb([255, 0, 0])));
        let input = stage1_input(&image);
        assert_eq!(input.len(), 3 * 640 * 640);
        assert!((input[0] - 1.0).abs() < 1e-6);
        assert!(input[640 * 640].abs() < 1e-6);
    }

    #[test]
    fn regressor_input_is_normalized_nchw() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(256, 256, Rgb([0, 0, 0])));
        let input = preprocess_regressor(&image);
        assert_eq!(input.shape(), &[1, 3, 384, 384]);

        // Recover the raw [0, 1] pixel value from each normalized channel: the
        // grayscale channel must be replicated across RGB before ImageNet
        // normalization.
        let raw = |channel: usize| {
            input[(0, channel, 0, 0)] * IMAGENET_STD[channel] + IMAGENET_MEAN[channel]
        };
        assert!((raw(0) - raw(1)).abs() < 1e-5);
        assert!((raw(1) - raw(2)).abs() < 1e-5);
        assert!((0.0..=1.0).contains(&raw(0)));
    }

    #[test]
    fn horizontal_flip_is_involution() {
        let input = Array4::<f32>::from_shape_fn((1, 3, 4, 5), |(_, c, r, col)| {
            (c * 100 + r * 10 + col) as f32
        });
        let flipped = horizontal_flip(&input);
        let restored = horizontal_flip(&flipped);
        assert_eq!(input, restored);
    }
}
