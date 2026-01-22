use peniko::ImageData;
use vello::{RenderParams, Renderer as VelloRenderer, Scene as VelloScene};
use wgpu::{Device, Queue, Texture, TextureView};
pub use wgpu_context::DeviceHandle;

pub trait CustomPaintSource: 'static {
    fn resume(&mut self, device_handle: &DeviceHandle);
    fn suspend(&mut self);
    fn render(
        &mut self,
        ctx: CustomPaintCtx<'_>,
        width: u32,
        height: u32,
        scale: f64,
    ) -> Option<TextureHandle>;
}

pub struct CustomPaintCtx<'r> {
    pub(crate) renderer: &'r mut VelloRenderer,
    pub(crate) device: &'r Device,
    pub(crate) queue: &'r Queue,
}

#[derive(Clone, PartialEq)]
pub struct TextureHandle(pub ImageData);

impl CustomPaintCtx<'_> {
    pub(crate) fn new<'a>(
        renderer: &'a mut VelloRenderer,
        device: &'a Device,
        queue: &'a Queue,
    ) -> CustomPaintCtx<'a> {
        CustomPaintCtx {
            renderer,
            device,
            queue,
        }
    }

    /// Get a reference to the wgpu device.
    pub fn device(&self) -> &Device {
        self.device
    }

    /// Get a reference to the wgpu queue.
    pub fn queue(&self) -> &Queue {
        self.queue
    }

    /// Register a texture with the Vello renderer for use as an image brush.
    pub fn register_texture(&mut self, texture: Texture) -> TextureHandle {
        TextureHandle(self.renderer.register_texture(texture))
    }

    /// Unregister a previously registered texture.
    pub fn unregister_texture(&mut self, handle: TextureHandle) {
        self.renderer.unregister_texture(handle.0);
    }

    /// Render a Vello scene to a texture using the shared Vello renderer.
    ///
    /// This is the recommended way to render Vello content in a CustomPaintSource,
    /// as it uses the same renderer instance as the main application, avoiding
    /// conflicts that occur when multiple Vello renderers exist on the same GPU.
    ///
    /// The texture must have been created with `TextureUsages::STORAGE_BINDING`
    /// for Vello's compute shaders to work.
    pub fn render_vello_scene(
        &mut self,
        scene: &VelloScene,
        texture_view: &TextureView,
        params: &RenderParams,
    ) -> Result<(), vello::Error> {
        self.renderer
            .render_to_texture(self.device, self.queue, scene, texture_view, params)
    }
}
