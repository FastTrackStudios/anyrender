use anyrender::{WindowHandle, WindowRenderer};
use debug_timer::debug_timer;
use peniko::Color;
use rustc_hash::FxHashMap;
use std::sync::{
    Arc,
    atomic::{self, AtomicU64},
};
use vello::{
    AaConfig, AaSupport, RenderParams, Renderer as VelloRenderer, RendererOptions,
    Scene as VelloScene,
};
use wgpu::{Features, Limits, PresentMode, Texture, TextureFormat, TextureUsages, TextureView};
use wgpu_context::{
    DeviceHandle, SurfaceRenderer, SurfaceRendererConfiguration, TextureConfiguration, WGPUContext,
};

use crate::post_processor::{PostProcessor, PostProcessorChain};
use crate::{CustomPaintSource, DEFAULT_THREADS, VelloScenePainter};

static PAINT_SOURCE_ID: AtomicU64 = AtomicU64::new(0);

// Simple struct to hold the state of the renderer
struct ActiveRenderState {
    renderer: VelloRenderer,
    render_surface: SurfaceRenderer<'static>,
    /// Texture for post-processing output (when post-processors are active)
    post_process_texture: Option<Texture>,
    post_process_view: Option<TextureView>,
}

#[allow(clippy::large_enum_variant)]
enum RenderState {
    Active(ActiveRenderState),
    Suspended,
}

impl RenderState {
    fn current_device_handle(&self) -> Option<&DeviceHandle> {
        let RenderState::Active(state) = self else {
            return None;
        };
        Some(&state.render_surface.device_handle)
    }
}

#[derive(Clone)]
pub struct VelloRendererOptions {
    pub features: Option<Features>,
    pub limits: Option<Limits>,
    pub base_color: Color,
    pub antialiasing_method: AaConfig,
}

impl Default for VelloRendererOptions {
    fn default() -> Self {
        Self {
            features: None,
            limits: None,
            base_color: Color::WHITE,
            antialiasing_method: AaConfig::Msaa16,
        }
    }
}

pub struct VelloWindowRenderer {
    // The fields MUST be in this order, so that the surface is dropped before the window
    // Window is cached even when suspended so that it can be reused when the app is resumed after being suspended
    render_state: RenderState,
    window_handle: Option<Arc<dyn WindowHandle>>,

    // Vello
    wgpu_context: WGPUContext,
    scene: VelloScene,
    config: VelloRendererOptions,

    custom_paint_sources: FxHashMap<u64, Box<dyn CustomPaintSource>>,

    /// Post-processing chain for applying effects to the rendered content
    post_processor_chain: PostProcessorChain,
}
impl VelloWindowRenderer {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self::with_options(VelloRendererOptions::default())
    }

    pub fn with_options(config: VelloRendererOptions) -> Self {
        let features = config.features.unwrap_or_default()
            | Features::CLEAR_TEXTURE
            | Features::PIPELINE_CACHE;
        Self {
            wgpu_context: WGPUContext::with_features_and_limits(
                Some(features),
                config.limits.clone(),
            ),
            config,
            render_state: RenderState::Suspended,
            window_handle: None,
            scene: VelloScene::new(),
            custom_paint_sources: FxHashMap::default(),
            post_processor_chain: PostProcessorChain::new(),
        }
    }

    /// Add a post-processor to the rendering pipeline.
    ///
    /// Post-processors are applied after the main scene render but before
    /// presentation to the screen. Multiple post-processors are applied in
    /// the order they are added.
    pub fn add_post_processor(&mut self, processor: Box<dyn PostProcessor>) {
        self.post_processor_chain.add(processor);

        // If we're already active, resume the processor and create the post-process texture
        if let RenderState::Active(state) = &mut self.render_state {
            let device = state.render_surface.device();
            let queue = state.render_surface.queue();
            let width = state.render_surface.config.width;
            let height = state.render_surface.config.height;
            // Use Rgba8Unorm for post-processing to match intermediate texture format
            // (required for copy-compatibility; blitter handles conversion to surface format)
            let pp_format = TextureFormat::Rgba8Unorm;

            self.post_processor_chain.resume(device, queue, pp_format, width, height);

            // Create post-process output texture if needed
            if state.post_process_texture.is_none() {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Post-process output texture"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: pp_format,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                state.post_process_texture = Some(texture);
                state.post_process_view = Some(view);
            }
        }
    }

    /// Clear all post-processors from the rendering pipeline.
    pub fn clear_post_processors(&mut self) {
        self.post_processor_chain.clear();
    }

    /// Returns true if there are any active post-processors.
    pub fn has_post_processors(&self) -> bool {
        !self.post_processor_chain.is_empty()
    }

    pub fn current_device_handle(&self) -> Option<&DeviceHandle> {
        self.render_state.current_device_handle()
    }

    pub fn register_custom_paint_source(&mut self, mut source: Box<dyn CustomPaintSource>) -> u64 {
        if let Some(device_handle) = self.render_state.current_device_handle() {
            source.resume(device_handle);
        }
        let id = PAINT_SOURCE_ID.fetch_add(1, atomic::Ordering::SeqCst);
        self.custom_paint_sources.insert(id, source);

        id
    }

    pub fn unregister_custom_paint_source(&mut self, id: u64) {
        if let Some(mut source) = self.custom_paint_sources.remove(&id) {
            source.suspend();
            drop(source);
        }
    }
}

impl WindowRenderer for VelloWindowRenderer {
    type ScenePainter<'a>
        = VelloScenePainter<'a, 'a>
    where
        Self: 'a;

    fn is_active(&self) -> bool {
        matches!(self.render_state, RenderState::Active(_))
    }

    fn resume(&mut self, window_handle: Arc<dyn WindowHandle>, width: u32, height: u32) {
        // Create wgpu_context::SurfaceRenderer
        let render_surface = pollster::block_on(self.wgpu_context.create_surface(
            window_handle.clone(),
            SurfaceRendererConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                formats: vec![TextureFormat::Rgba8Unorm, TextureFormat::Bgra8Unorm],
                width,
                height,
                present_mode: PresentMode::AutoVsync,
                desired_maximum_frame_latency: 2,
                alpha_mode: wgpu::CompositeAlphaMode::Auto,
                view_formats: vec![],
            },
            Some(TextureConfiguration {
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            }),
        ))
        .expect("Error creating surface");

        // Create vello::Renderer
        let renderer = VelloRenderer::new(
            render_surface.device(),
            RendererOptions {
                antialiasing_support: AaSupport::all(),
                use_cpu: false,
                num_init_threads: DEFAULT_THREADS,
                // TODO: add pipeline cache
                pipeline_cache: None,
            },
        )
        .unwrap();

        // Resume custom paint sources
        let device_handle = &render_surface.device_handle;
        for source in self.custom_paint_sources.values_mut() {
            source.resume(device_handle)
        }

        // Create post-process texture if we have processors
        // Use Rgba8Unorm for post-processing to match intermediate texture format
        // (required for copy-compatibility; blitter handles conversion to surface format)
        let pp_format = TextureFormat::Rgba8Unorm;
        let (post_process_texture, post_process_view) = if !self.post_processor_chain.is_empty() {
            let texture = render_surface.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("Post-process output texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: pp_format,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            (Some(texture), Some(view))
        } else {
            (None, None)
        };

        // Resume post-processor chain
        if !self.post_processor_chain.is_empty() {
            let device = render_surface.device();
            let queue = render_surface.queue();
            self.post_processor_chain.resume(device, queue, pp_format, width, height);
        }

        // Set state to Active
        self.window_handle = Some(window_handle);
        self.render_state = RenderState::Active(ActiveRenderState {
            renderer,
            render_surface,
            post_process_texture,
            post_process_view,
        });
    }

    fn suspend(&mut self) {
        // Suspend custom paint sources
        for source in self.custom_paint_sources.values_mut() {
            source.suspend()
        }

        // Suspend post-processor chain
        self.post_processor_chain.suspend();

        // Set state to Suspended
        self.render_state = RenderState::Suspended;
    }

    fn set_size(&mut self, width: u32, height: u32) {
        if let RenderState::Active(state) = &mut self.render_state {
            state.render_surface.resize(width, height);

            // Resize post-process textures if we have processors
            if !self.post_processor_chain.is_empty() {
                let device = state.render_surface.device();
                // Use Rgba8Unorm for post-processing to match intermediate texture format
                let pp_format = TextureFormat::Rgba8Unorm;

                // Recreate post-process output texture
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Post-process output texture"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: pp_format,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                state.post_process_texture = Some(texture);
                state.post_process_view = Some(view);

                // Resize post-processor chain intermediate textures
                self.post_processor_chain.resize(device, pp_format, width, height);
            }
        };
    }

    fn render<F: FnOnce(&mut Self::ScenePainter<'_>)>(&mut self, draw_fn: F) {
        let RenderState::Active(state) = &mut self.render_state else {
            return;
        };

        let render_surface = &state.render_surface;

        // Get device and queue references before mutably borrowing renderer
        let device = render_surface.device();
        let queue = render_surface.queue();

        debug_timer!(timer, feature = "log_frame_times");

        // Regenerate the vello scene
        draw_fn(&mut VelloScenePainter {
            inner: &mut self.scene,
            renderer: Some(&mut state.renderer),
            device: Some(device),
            queue: Some(queue),
            custom_paint_sources: Some(&mut self.custom_paint_sources),
        });
        timer.record_time("cmd");

        state
            .renderer
            .render_to_texture(
                render_surface.device(),
                render_surface.queue(),
                &self.scene,
                &render_surface.target_texture_view(),
                &RenderParams {
                    base_color: self.config.base_color,
                    width: render_surface.config.width,
                    height: render_surface.config.height,
                    antialiasing_method: self.config.antialiasing_method,
                },
            )
            .expect("failed to render to texture");
        timer.record_time("render");

        // Apply post-processing if we have processors
        if !self.post_processor_chain.is_empty() {
            if let Some(post_process_view) = &state.post_process_view {
                let device = render_surface.device();
                let queue = render_surface.queue();
                let width = render_surface.config.width;
                let height = render_surface.config.height;
                // Use Rgba8Unorm for post-processing to match intermediate texture format
                let pp_format = TextureFormat::Rgba8Unorm;

                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Post-process encoder"),
                });

                // Run post-processing chain
                self.post_processor_chain.process(
                    device,
                    queue,
                    &mut encoder,
                    &render_surface.target_texture_view(),
                    post_process_view,
                    width,
                    height,
                    pp_format,
                );

                // Copy post-processed result back to target texture for presentation
                let target_view = render_surface.target_texture_view();
                encoder.copy_texture_to_texture(
                    state.post_process_texture.as_ref().unwrap().as_image_copy(),
                    target_view.texture().as_image_copy(),
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );

                queue.submit(std::iter::once(encoder.finish()));
            }
            timer.record_time("post_process");
        }

        render_surface.maybe_blit_and_present();
        timer.record_time("present");

        render_surface.device().poll(wgpu::PollType::Wait).unwrap();

        timer.record_time("wait");
        timer.print_times("vello: ");

        // static COUNTER: AtomicU64 = AtomicU64::new(0);
        // println!("FRAME {}", COUNTER.fetch_add(1, atomic::Ordering::Relaxed));

        // Empty the Vello scene (memory optimisation)
        self.scene.reset();
    }
}
