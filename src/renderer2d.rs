use miniquad as mq;
use glam as g;
use bytemuck::{Pod, Zeroable};

use crate::math::{Color, Vec2};
use crate::assets::Texture;

/// Simple orthographic camera centered at (0,0).
#[derive(Clone, Copy)]
pub struct Camera2D {
    pub proj: g::Mat4,
}

impl Camera2D {
    pub fn new_centered(width: f32, height: f32) -> Self {
        // Ortho with origin at center, +Y up
        let l = -width * 0.5;
        let r =  width * 0.5;
        let b = -height * 0.5;
        let t =  height * 0.5;
        let proj = g::Mat4::orthographic_rh_gl(l, r, b, t, -1.0, 1.0);
        Self { proj }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    pos: [f32; 2],
    col: [f32; 4],
}

#[derive(Clone)]
pub struct Renderer2D {
    camera: Camera2D,
    clear_color: Color,
    
    // GPU resources
    pipeline: Option<mq::Pipeline>,
    vertex_buffer: Option<mq::BufferId>,
    index_buffer: Option<mq::BufferId>,
    shader: Option<mq::ShaderId>,
    
    // CPU-side batch
    verts: Vec<Vertex>,
    indices: Vec<u16>,
}

impl Renderer2D {
    pub fn new() -> Self {
        Self {
            camera: Camera2D { proj: g::Mat4::IDENTITY },
            clear_color: Color::from_rgba(0, 0, 0, 255),
            pipeline: None,
            vertex_buffer: None,
            index_buffer: None,
            shader: None,
            verts: Vec::with_capacity(1024),
            indices: Vec::with_capacity(1024),
        }
    }

    pub fn set_camera(&mut self, cam: Camera2D) { self.camera = cam; }

    pub fn resize(&mut self, _ctx: &mut mq::Context, _w: f32, _h: f32) {
        // nothing required (camera already set by caller)
    }

    pub fn begin(&mut self, ctx: &mut mq::Context, clear: Color) {
        self.clear_color = clear;
        ctx.begin_default_pass(mq::PassAction::clear_color(clear.0, clear.1, clear.2, clear.3));
        
        // Initialize GPU resources if needed
        if self.pipeline.is_none() {
            self.init_gpu_resources(ctx);
        }
        
        self.verts.clear();
        self.indices.clear();
    }

    pub fn end(&mut self, ctx: &mut mq::Context) {
        // Upload and render the batch
        if !self.verts.is_empty() && self.pipeline.is_some() {
            if let (Some(pipeline), Some(vbuf), Some(ibuf)) = (self.pipeline, self.vertex_buffer, self.index_buffer) {
                ctx.apply_pipeline(&pipeline);
                
                // Upload vertex data - use a different approach to avoid type issues
                let vertex_bytes = bytemuck::cast_slice::<Vertex, u8>(&self.verts);
                ctx.buffer_update(vbuf, mq::BufferSource::slice(vertex_bytes));
                
                // Upload index data - use a different approach to avoid type issues
                let index_bytes = bytemuck::cast_slice::<u16, u8>(&self.indices);
                ctx.buffer_update(ibuf, mq::BufferSource::slice(index_bytes));
                
                // Apply bindings
                let bindings = mq::Bindings {
                    vertex_buffers: vec![vbuf],
                    index_buffer: ibuf,
                    images: vec![],
                };
                ctx.apply_bindings(&bindings);
                
                // Apply uniforms
                #[repr(C)] 
                #[derive(bytemuck::Pod, bytemuck::Zeroable, Copy, Clone)]
                struct Uniforms { 
                    u_proj: [[f32;4];4] 
                }
                let uniforms = Uniforms { 
                    u_proj: self.camera.proj.to_cols_array_2d() 
                };
                ctx.apply_uniforms(mq::UniformsSource::table(&uniforms));
                
                // Draw
                ctx.draw(0, self.indices.len() as i32, 1);
            }
        }
        ctx.end_render_pass();
    }

    /// Draw a colored quad (in pixels; camera controls mapping).
    pub fn solid_quad(&mut self, center: Vec2, size: Vec2, color: Color) {
        self.push_quad(center, size, color);
    }

    /// Draw a textured quad with UVs spanning entire texture.
    pub fn textured_quad(&mut self, center: Vec2, size: Vec2, _tex: &Texture, tint: Color) {
        self.push_quad(center, size, tint);
    }

    pub fn make_solid_texture(&mut self, _rgba: [u8;4]) -> Texture {
        // For now, return a dummy texture
        // We'll implement actual texture creation in a future iteration
        Texture { 
            id: unsafe { std::mem::zeroed() }, 
            width: 1, 
            height: 1 
        }
    }

    // --- internals ---

    fn init_gpu_resources(&mut self, ctx: &mut mq::Context) {
        // Create shader
        let shader = ctx.new_shader(
            mq::ShaderSource::Glsl {
                vertex: VERT,
                fragment: FRAG,
            },
            mq::ShaderMeta {
                images: vec![],
                uniforms: mq::UniformBlockLayout {
                    uniforms: vec![mq::UniformDesc::new("u_proj", mq::UniformType::Mat4)],
                },
            },
        ).expect("Failed to create shader");
        
        // Create pipeline
        let pipeline = ctx.new_pipeline(
            &[mq::BufferLayout::default()],
            &[
                mq::VertexAttribute::new("pos", mq::VertexFormat::Float2),
                mq::VertexAttribute::new("col", mq::VertexFormat::Float4),
            ],
            shader,
            mq::PipelineParams {
                color_blend: Some(mq::BlendState::new(
                    mq::Equation::Add,
                    mq::BlendFactor::One,
                    mq::BlendFactor::OneMinusValue(mq::BlendValue::SourceAlpha),
                )),
                depth_test: mq::Comparison::Always,
                ..Default::default()
            },
        );
        
        // Create buffers with initial data
        let initial_verts = vec![
            Vertex { pos: [0.0, 0.0], col: [1.0, 1.0, 1.0, 1.0] },
            Vertex { pos: [1.0, 0.0], col: [1.0, 1.0, 1.0, 1.0] },
            Vertex { pos: [1.0, 1.0], col: [1.0, 1.0, 1.0, 1.0] },
            Vertex { pos: [0.0, 1.0], col: [1.0, 1.0, 1.0, 1.0] },
        ];
        
        let initial_indices = vec![0u16, 1, 2, 0, 2, 3];
        
        // Use byte slices to avoid type issues
        let vertex_bytes = bytemuck::cast_slice::<Vertex, u8>(&initial_verts);
        let index_bytes = bytemuck::cast_slice::<u16, u8>(&initial_indices);
        
        let vertex_buffer = ctx.new_buffer(
            mq::BufferType::VertexBuffer,
            mq::BufferUsage::Stream,
            mq::BufferSource::slice(vertex_bytes),
        );
        
        let index_buffer = ctx.new_buffer(
            mq::BufferType::IndexBuffer,
            mq::BufferUsage::Stream,
            mq::BufferSource::slice(index_bytes),
        );
        
        self.shader = Some(shader);
        self.pipeline = Some(pipeline);
        self.vertex_buffer = Some(vertex_buffer);
        self.index_buffer = Some(index_buffer);
    }

    fn push_quad(&mut self, center: Vec2, size: Vec2, color: Color) {
        let hx = size.x * 0.5;
        let hy = size.y * 0.5;

        let (l, r, b, t) = (-hx, hx, -hy, hy);
        let c = [color.0, color.1, color.2, color.3];

        let base = self.verts.len() as u16;

        self.verts.extend_from_slice(&[
            Vertex { pos: [center.x + l, center.y + b], col: c },
            Vertex { pos: [center.x + r, center.y + b], col: c },
            Vertex { pos: [center.x + r, center.y + t], col: c },
            Vertex { pos: [center.x + l, center.y + t], col: c },
        ]);

        self.indices.extend_from_slice(&[
            base, base+1, base+2,
            base, base+2, base+3,
        ]);
    }
}

// Simple shader for colored quads
const VERT: &str = r#"#version 100
attribute vec2 pos;
attribute vec4 col;

uniform mat4 u_proj;

varying lowp vec4 v_col;

void main() {
    v_col = col;
    gl_Position = u_proj * vec4(pos, 0.0, 1.0);
}
"#;

const FRAG: &str = r#"#version 100
precision mediump float;

varying lowp vec4 v_col;

void main() {
    gl_FragColor = v_col;
}
"#;
