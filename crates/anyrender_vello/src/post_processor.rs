//! Post-processing support for applying GPU shaders to rendered content.
//!
//! This module provides a trait and utilities for adding post-processing effects
//! like blur, glow, color grading, etc. to the rendered Dioxus UI.

use wgpu::{
    BindGroup, BindGroupLayout, CommandEncoder, Device, Queue, RenderPipeline, Sampler,
    ShaderModule, Texture, TextureFormat, TextureView,
};

/// Context provided to post-processors during rendering.
pub struct PostProcessContext<'a> {
    /// The WGPU device for creating GPU resources.
    pub device: &'a Device,
    /// The WGPU queue for submitting commands.
    pub queue: &'a Queue,
    /// The command encoder for recording GPU commands.
    pub encoder: &'a mut CommandEncoder,
    /// Width of the render target in pixels.
    pub width: u32,
    /// Height of the render target in pixels.
    pub height: u32,
    /// The texture format being used.
    pub format: TextureFormat,
}

/// Trait for implementing post-processing effects.
///
/// Post-processors receive the rendered UI as a texture and can apply
/// GPU-based effects before the final presentation to the screen.
///
/// # Example
///
/// ```ignore
/// struct BlurPostProcessor {
///     pipeline: RenderPipeline,
///     bind_group_layout: BindGroupLayout,
/// }
///
/// impl PostProcessor for BlurPostProcessor {
///     fn process(
///         &mut self,
///         ctx: PostProcessContext<'_>,
///         input: &TextureView,
///         output: &TextureView,
///     ) {
///         // Apply blur shader
///     }
/// }
/// ```
pub trait PostProcessor: Send + 'static {
    /// Initialize or reinitialize the post-processor with a new device.
    ///
    /// Called when the renderer is resumed or the device changes.
    fn resume(&mut self, device: &Device, queue: &Queue, format: TextureFormat);

    /// Clean up resources when the renderer is suspended.
    fn suspend(&mut self);

    /// Process the input texture and write the result to the output texture.
    ///
    /// The input texture contains the rendered UI, and the output texture
    /// should contain the post-processed result.
    fn process(
        &mut self,
        ctx: PostProcessContext<'_>,
        input: &TextureView,
        output: &TextureView,
    );

    /// Returns true if this post-processor needs a separate output texture.
    ///
    /// If false, the processor can render directly back to the input texture
    /// (in-place processing). Default is true (separate output texture).
    fn needs_separate_output(&self) -> bool {
        true
    }
}

/// A chain of post-processors applied in sequence.
pub struct PostProcessorChain {
    processors: Vec<Box<dyn PostProcessor>>,
    /// Intermediate texture for ping-pong rendering between processors
    intermediate_texture: Option<Texture>,
    intermediate_view: Option<TextureView>,
}

impl PostProcessorChain {
    /// Create a new empty post-processor chain.
    pub fn new() -> Self {
        Self {
            processors: Vec::new(),
            intermediate_texture: None,
            intermediate_view: None,
        }
    }

    /// Add a post-processor to the chain.
    pub fn add(&mut self, processor: Box<dyn PostProcessor>) {
        self.processors.push(processor);
    }

    /// Remove all post-processors from the chain.
    pub fn clear(&mut self) {
        self.processors.clear();
    }

    /// Returns true if the chain has any processors.
    pub fn is_empty(&self) -> bool {
        self.processors.is_empty()
    }

    /// Resume all processors in the chain.
    pub fn resume(&mut self, device: &Device, queue: &Queue, format: TextureFormat, width: u32, height: u32) {
        for processor in &mut self.processors {
            processor.resume(device, queue, format);
        }

        // Create intermediate texture for ping-pong rendering if we have multiple processors
        if self.processors.len() > 1 {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Post-process intermediate texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.intermediate_texture = Some(texture);
            self.intermediate_view = Some(view);
        }
    }

    /// Suspend all processors in the chain.
    pub fn suspend(&mut self) {
        for processor in &mut self.processors {
            processor.suspend();
        }
        self.intermediate_texture = None;
        self.intermediate_view = None;
    }

    /// Resize the intermediate texture.
    pub fn resize(&mut self, device: &Device, format: TextureFormat, width: u32, height: u32) {
        if self.processors.len() > 1 {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Post-process intermediate texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.intermediate_texture = Some(texture);
            self.intermediate_view = Some(view);
        }
    }

    /// Process through all post-processors in the chain.
    ///
    /// Uses ping-pong rendering between textures for multiple processors.
    pub fn process(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        input: &TextureView,
        output: &TextureView,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) {
        if self.processors.is_empty() {
            return;
        }

        let num_processors = self.processors.len();

        for (i, processor) in self.processors.iter_mut().enumerate() {
            let is_last = i == num_processors - 1;
            let is_first = i == 0;

            // Determine input and output for this pass
            let (pass_input, pass_output) = if num_processors == 1 {
                // Single processor: input -> output
                (input, output)
            } else if is_first {
                // First of multiple: input -> intermediate
                (input, self.intermediate_view.as_ref().unwrap())
            } else if is_last {
                // Last of multiple: intermediate -> output
                (self.intermediate_view.as_ref().unwrap(), output)
            } else {
                // Middle: would need second intermediate (not yet supported)
                // For now, just use intermediate -> output (lossy for >2 processors)
                (self.intermediate_view.as_ref().unwrap(), output)
            };

            let ctx = PostProcessContext {
                device,
                queue,
                encoder,
                width,
                height,
                format,
            };

            processor.process(ctx, pass_input, pass_output);
        }
    }
}

impl Default for PostProcessorChain {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper struct for creating simple full-screen post-processing shaders.
pub struct FullScreenQuad {
    pipeline: Option<RenderPipeline>,
    bind_group_layout: Option<BindGroupLayout>,
    sampler: Option<Sampler>,
}

impl FullScreenQuad {
    /// Create a new full-screen quad renderer.
    pub fn new() -> Self {
        Self {
            pipeline: None,
            bind_group_layout: None,
            sampler: None,
        }
    }

    /// Initialize the full-screen quad with a fragment shader.
    ///
    /// The vertex shader is provided automatically and outputs UV coordinates
    /// in the range [0, 1].
    pub fn init(&mut self, device: &Device, format: TextureFormat, fragment_shader: &ShaderModule) {
        // Create bind group layout for texture + sampler
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Post-process bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // Create sampler
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Post-process sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // Create pipeline layout
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Post-process pipeline layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        // Built-in vertex shader for full-screen quad
        let vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Full-screen quad vertex shader"),
            source: wgpu::ShaderSource::Wgsl(FULLSCREEN_QUAD_VERTEX_SHADER.into()),
        });

        // Create render pipeline
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Post-process pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &vertex_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: fragment_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        self.pipeline = Some(pipeline);
        self.bind_group_layout = Some(bind_group_layout);
        self.sampler = Some(sampler);
    }

    /// Create a bind group for a specific input texture.
    pub fn create_bind_group(&self, device: &Device, input: &TextureView) -> Option<BindGroup> {
        let layout = self.bind_group_layout.as_ref()?;
        let sampler = self.sampler.as_ref()?;

        Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Post-process bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(input),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        }))
    }

    /// Render the full-screen quad to the output texture.
    pub fn render(
        &self,
        encoder: &mut CommandEncoder,
        output: &TextureView,
        bind_group: &BindGroup,
    ) {
        let Some(pipeline) = &self.pipeline else {
            return;
        };

        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Post-process render pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

impl Default for FullScreenQuad {
    fn default() -> Self {
        Self::new()
    }
}

/// Built-in vertex shader for full-screen quad rendering.
///
/// Outputs UV coordinates in the range [0, 1] for the fragment shader.
const FULLSCREEN_QUAD_VERTEX_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_idx: u32) -> VertexOutput {
    // Generate a full-screen triangle (more efficient than a quad)
    // Vertex 0: (-1, -1), UV (0, 1)
    // Vertex 1: (3, -1),  UV (2, 1)
    // Vertex 2: (-1, 3),  UV (0, -1)
    var output: VertexOutput;
    let x = f32(i32(vertex_idx & 1u) * 2 - 1);
    let y = f32(i32(vertex_idx >> 1u) * 2 - 1);

    // Full-screen triangle that covers the viewport
    output.position = vec4<f32>(
        f32(i32(vertex_idx) / 2) * 4.0 - 1.0,
        f32(i32(vertex_idx) % 2) * 4.0 - 1.0,
        0.0,
        1.0
    );

    // UV coordinates [0, 1]
    output.uv = vec2<f32>(
        f32(i32(vertex_idx) / 2) * 2.0,
        1.0 - f32(i32(vertex_idx) % 2) * 2.0
    );

    return output;
}
"#;

// ============================================================================
// Example Post-Processors
// ============================================================================

/// A simple post-processor that inverts the colors of the rendered content.
///
/// This is primarily useful as a test/example of the post-processing system.
pub struct InvertPostProcessor {
    quad: FullScreenQuad,
}

impl InvertPostProcessor {
    pub fn new() -> Self {
        Self {
            quad: FullScreenQuad::new(),
        }
    }
}

impl Default for InvertPostProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl PostProcessor for InvertPostProcessor {
    fn resume(&mut self, device: &Device, _queue: &Queue, format: TextureFormat) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Invert post-processor shader"),
            source: wgpu::ShaderSource::Wgsl(INVERT_SHADER.into()),
        });
        self.quad.init(device, format, &shader);
    }

    fn suspend(&mut self) {
        // Resources will be dropped when the quad is dropped
    }

    fn process(
        &mut self,
        ctx: PostProcessContext<'_>,
        input: &TextureView,
        output: &TextureView,
    ) {
        if let Some(bind_group) = self.quad.create_bind_group(ctx.device, input) {
            self.quad.render(ctx.encoder, output, &bind_group);
        }
    }
}

const INVERT_SHADER: &str = r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let color = textureSample(input_texture, input_sampler, in.uv);
    return vec4<f32>(1.0 - color.rgb, color.a);
}
"#;

/// A simple box blur post-processor.
///
/// Applies a 5x5 box blur to the rendered content.
pub struct BoxBlurPostProcessor {
    quad: FullScreenQuad,
    radius: f32,
}

impl BoxBlurPostProcessor {
    /// Create a new box blur post-processor with the given blur radius.
    ///
    /// The radius controls the strength of the blur effect.
    /// A value of 1.0 gives a subtle blur, higher values are stronger.
    pub fn new(radius: f32) -> Self {
        Self {
            quad: FullScreenQuad::new(),
            radius,
        }
    }

    /// Set the blur radius.
    pub fn set_radius(&mut self, radius: f32) {
        self.radius = radius;
    }
}

impl Default for BoxBlurPostProcessor {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl PostProcessor for BoxBlurPostProcessor {
    fn resume(&mut self, device: &Device, _queue: &Queue, format: TextureFormat) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Box blur post-processor shader"),
            source: wgpu::ShaderSource::Wgsl(BOX_BLUR_SHADER.into()),
        });
        self.quad.init(device, format, &shader);
    }

    fn suspend(&mut self) {
        // Resources will be dropped when the quad is dropped
    }

    fn process(
        &mut self,
        ctx: PostProcessContext<'_>,
        input: &TextureView,
        output: &TextureView,
    ) {
        if let Some(bind_group) = self.quad.create_bind_group(ctx.device, input) {
            self.quad.render(ctx.encoder, output, &bind_group);
        }
    }
}

const BOX_BLUR_SHADER: &str = r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex_size = vec2<f32>(textureDimensions(input_texture));
    let pixel_size = 1.0 / tex_size;

    // 5x5 box blur
    var color = vec4<f32>(0.0);
    for (var x = -2; x <= 2; x++) {
        for (var y = -2; y <= 2; y++) {
            let offset = vec2<f32>(f32(x), f32(y)) * pixel_size;
            color += textureSample(input_texture, input_sampler, in.uv + offset);
        }
    }
    color /= 25.0;

    return color;
}
"#;

/// A grayscale post-processor that converts the rendered content to grayscale.
pub struct GrayscalePostProcessor {
    quad: FullScreenQuad,
}

impl GrayscalePostProcessor {
    pub fn new() -> Self {
        Self {
            quad: FullScreenQuad::new(),
        }
    }
}

impl Default for GrayscalePostProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl PostProcessor for GrayscalePostProcessor {
    fn resume(&mut self, device: &Device, _queue: &Queue, format: TextureFormat) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Grayscale post-processor shader"),
            source: wgpu::ShaderSource::Wgsl(GRAYSCALE_SHADER.into()),
        });
        self.quad.init(device, format, &shader);
    }

    fn suspend(&mut self) {
        // Resources will be dropped when the quad is dropped
    }

    fn process(
        &mut self,
        ctx: PostProcessContext<'_>,
        input: &TextureView,
        output: &TextureView,
    ) {
        if let Some(bind_group) = self.quad.create_bind_group(ctx.device, input) {
            self.quad.render(ctx.encoder, output, &bind_group);
        }
    }
}

const GRAYSCALE_SHADER: &str = r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var input_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let color = textureSample(input_texture, input_sampler, in.uv);
    // Use luminance weights for perceptually accurate grayscale
    let gray = dot(color.rgb, vec3<f32>(0.299, 0.587, 0.114));
    return vec4<f32>(gray, gray, gray, color.a);
}
"#;
