//! GPU-first radiograph preview.
//!
//! Preferred path: WebGPU (`wgpu`) renders the radiograph through a WGSL
//! shader that applies window/level (brightness/contrast) per fragment.
//!
//! Fallback path: if WebGPU is missing (older browsers, disabled flags, no
//! adapter, device request failure, lost surface) the same image is drawn with
//! Canvas2D and CSS filters. The UI never blocks on GPU availability and the
//! assessment flow keeps working.

use image::RgbaImage;
use js_sys::Reflect;
use wasm_bindgen::prelude::*;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, ImageData};

const SHADER: &str = r#"
struct Uniforms {
  brightness: f32,
  contrast: f32,
  _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var image_tex: texture_2d<f32>;
@group(0) @binding(2) var image_sampler: sampler;

struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0)
  );

  var out: VertexOut;
  out.position = vec4<f32>(positions[index], 0.0, 1.0);
  out.uv = uvs[index];
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let color = textureSample(image_tex, image_sampler, in.uv);
  let leveled = (color.rgb - vec3<f32>(0.5)) * (1.0 + u.contrast)
    + vec3<f32>(0.5) + vec3<f32>(u.brightness);
  return vec4<f32>(clamp(leveled, vec3<f32>(0.0), vec3<f32>(1.0)), color.a);
}
"#;

/// Renderer facade used by the UI.
pub enum Preview {
    Gpu(GpuPreview),
    Cpu(CpuPreview),
}

impl Preview {
    pub async fn new(canvas: HtmlCanvasElement) -> Self {
        if !webgpu_available() {
            web_sys::console::info_1(&JsValue::from_str(
                "WebGPU unavailable; using Canvas2D fallback",
            ));
            return Preview::Cpu(CpuPreview::new(canvas));
        }

        match GpuPreview::new(canvas.clone()).await {
            Ok(gpu) => Preview::Gpu(gpu),
            Err(error) => {
                web_sys::console::warn_2(
                    &JsValue::from_str("WebGPU init failed; falling back to Canvas2D:"),
                    &JsValue::from_str(&error),
                );
                // A failed WebGPU attempt may already have claimed the canvas
                // with a WebGPU context, which permanently blocks
                // `getContext("2d")`. Replace the element so the fallback can
                // actually draw.
                let fresh = replace_with_fresh_canvas(&canvas);
                Preview::Cpu(CpuPreview::new(fresh))
            }
        }
    }

    pub fn set_image(&mut self, image: &RgbaImage) {
        match self {
            Preview::Gpu(gpu) => gpu.set_image(image),
            Preview::Cpu(cpu) => cpu.set_image(image),
        }
    }

    pub fn set_levels(&mut self, brightness: f32, contrast: f32) {
        match self {
            Preview::Gpu(gpu) => gpu.set_levels(brightness, contrast),
            Preview::Cpu(cpu) => cpu.set_levels(brightness, contrast),
        }
    }

    /// Force a repaint. Needed after the canvas becomes visible: a WebGPU frame
    /// rendered while the element was `display:none` may never be presented.
    pub fn redraw(&mut self) {
        match self {
            Preview::Gpu(gpu) => gpu.render(),
            Preview::Cpu(cpu) => cpu.apply_filter(),
        }
    }
}

/// Clone the canvas element and swap it into the DOM. Used only when a failed
/// WebGPU initialization has locked the original canvas to a WebGPU context.
fn replace_with_fresh_canvas(canvas: &HtmlCanvasElement) -> HtmlCanvasElement {
    let fresh = canvas
        .clone_node_with_deep(true)
        .ok()
        .and_then(|node| node.dyn_into::<HtmlCanvasElement>().ok())
        .unwrap_or_else(|| canvas.clone());

    if let Some(parent) = canvas.parent_node() {
        let _ = parent.replace_child(&fresh, canvas);
    }
    fresh
}

fn webgpu_available() -> bool {
    let Some(window) = web_sys::window() else {
        return false;
    };
    Reflect::has(&window.navigator(), &JsValue::from_str("gpu")).unwrap_or(false)
}

pub struct GpuPreview {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    _texture: Option<wgpu::Texture>,
    brightness: f32,
    contrast: f32,
}

impl GpuPreview {
    async fn new(canvas: HtmlCanvasElement) -> Result<Self, String> {
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);

        let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_descriptor.backends = wgpu::Backends::BROWSER_WEBGPU;
        let instance = wgpu::Instance::new(instance_descriptor);

        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|error| format!("could not create surface: {error}"))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|error| format!("no WebGPU adapter: {error}"))?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("bone-age-webgpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await
            .map_err(|error| format!("WebGPU device request failed: {error}"))?;

        let config = surface
            .get_default_config(&adapter, width, height)
            .ok_or_else(|| "surface is not supported by the adapter".to_owned())?;
        surface.configure(&device, &config);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radiograph-window-level"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("preview-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("preview-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("preview-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview-uniforms"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("preview-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // A 1x1 transparent texture keeps the bind group valid before the first
        // study is loaded.
        let placeholder = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview-placeholder"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &placeholder,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0, 0, 0, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        let bind_group = create_bind_group(
            &device,
            &bind_group_layout,
            &uniform,
            &placeholder,
            &sampler,
        );

        let mut gpu = Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            bind_group,
            uniform,
            sampler,
            _texture: Some(placeholder),
            brightness: 0.0,
            contrast: 0.0,
        };
        gpu.render();
        Ok(gpu)
    }

    fn set_image(&mut self, image: &RgbaImage) {
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            return;
        }

        if self.config.width != width || self.config.height != height {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
        }

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("radiograph"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            image.as_raw(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let layout = self.pipeline.get_bind_group_layout(0);
        self.bind_group = create_bind_group(
            &self.device,
            &layout,
            &self.uniform,
            &texture,
            &self.sampler,
        );
        self._texture = Some(texture);
        self.render();
    }

    fn set_levels(&mut self, brightness: f32, contrast: f32) {
        self.brightness = brightness.clamp(-1.0, 1.0);
        self.contrast = contrast.clamp(-1.0, 2.0);
        self.queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::cast_slice(&[self.brightness, self.contrast, 0.0, 0.0]),
        );
        self.render();
    }

    fn render(&mut self) {
        let (frame, reconfigure_after) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            // Transient states: skip this frame rather than blocking the UI.
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview-encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("preview-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.012,
                            g: 0.024,
                            b: 0.035,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);

        if reconfigure_after {
            self.surface.configure(&self.device, &self.config);
        }
    }
}

fn create_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    texture: &wgpu::Texture,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("preview-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

pub struct CpuPreview {
    canvas: HtmlCanvasElement,
    /// `None` only when the browser has no 2D canvas at all; every operation
    /// becomes a no-op instead of panicking.
    context: Option<CanvasRenderingContext2d>,
    brightness: f32,
    contrast: f32,
}

impl CpuPreview {
    fn new(canvas: HtmlCanvasElement) -> Self {
        let context = canvas
            .get_context("2d")
            .ok()
            .flatten()
            .and_then(|context| context.dyn_into::<CanvasRenderingContext2d>().ok());

        if context.is_none() {
            web_sys::console::error_1(&JsValue::from_str(
                "Canvas2D is unavailable; preview disabled",
            ));
        }

        Self {
            canvas,
            context,
            brightness: 0.0,
            contrast: 0.0,
        }
    }

    fn set_image(&mut self, image: &RgbaImage) {
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            return;
        }
        self.canvas.set_width(width);
        self.canvas.set_height(height);

        match ImageData::new_with_u8_clamped_array_and_sh(
            wasm_bindgen::Clamped(image.as_raw().as_slice()),
            width,
            height,
        ) {
            Ok(data) => {
                if let Some(context) = &self.context {
                    if let Err(error) = context.put_image_data(&data, 0.0, 0.0) {
                        web_sys::console::error_2(
                            &JsValue::from_str("Canvas2D putImageData failed"),
                            &error,
                        );
                    }
                }
                self.apply_filter();
            }
            Err(error) => web_sys::console::error_2(
                &JsValue::from_str("could not build preview ImageData"),
                &error,
            ),
        }
    }

    fn set_levels(&mut self, brightness: f32, contrast: f32) {
        self.brightness = brightness;
        self.contrast = contrast;
        self.apply_filter();
    }

    fn apply_filter(&self) {
        let brightness = (1.0 + self.brightness).max(0.0);
        let contrast = (1.0 + self.contrast).max(0.0);
        let _ = self.canvas.style().set_property(
            "filter",
            &format!("brightness({brightness:.3}) contrast({contrast:.3})"),
        );
    }
}
