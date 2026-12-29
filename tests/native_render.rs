//! Native offscreen pipeline validation.
//!
//! This test mirrors the WebGPU resource layout from `src/engine.rs`, runs the
//! real WGSL shaders on a native wgpu Vulkan adapter when one is available, and
//! checks that a frame renders to a non-trivial tonemapped image. It skips
//! cleanly in headless CI without a GPU adapter.

use std::borrow::Cow;
use std::mem::size_of;
use std::num::NonZeroU64;

use blackhole::adaptive::{Tier, TIERS};
use blackhole::camera::OrbitCamera;
use blackhole::layout::*;
use blackhole::preset::BlackHolePreset;
use blackhole::shaders;
use blackhole::workgroup::{dispatch_2d, pixels, WorkgroupSize, WG_16X16, WG_8X8};
use bytemuck::bytes_of;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;

fn uniform_entry(binding: u32, min_size: u64) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::all(),
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(min_size),
        },
        count: None,
    }
}

fn storage_entry(binding: u32, min_size: Option<u64>) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: min_size.and_then(NonZeroU64::new),
        },
        count: None,
    }
}

fn storage_texture_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::StorageTexture {
            access: StorageTextureAccess::WriteOnly,
            format: TextureFormat::Rgba16Float,
            view_dimension: TextureViewDimension::D2,
        },
        count: None,
    }
}

fn sampled_texture_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

struct Gpu {
    device: Device,
    queue: Queue,
}

struct Resources {
    hdr_view: TextureView,
    bloom_a_view: TextureView,
    bloom_b_view: TextureView,
    globals_layout: BindGroupLayout,
    globals_bind_group: BindGroup,
    ray_layout: BindGroupLayout,
    ray_bind_group: BindGroup,
    geodesic_bind_group: BindGroup,
    bloom_layout: BindGroupLayout,
    bloom_h_bind_group: BindGroup,
    bloom_v_bind_group: BindGroup,
    tonemap_layout: BindGroupLayout,
    tonemap_bind_group: BindGroup,
    compact_8: ComputePipeline,
    finalize: ComputePipeline,
    geodesic_8: ComputePipeline,
    compact_16: ComputePipeline,
    geodesic_16: ComputePipeline,
    bloom_h: ComputePipeline,
    bloom_v: ComputePipeline,
    tonemap: RenderPipeline,
    frame_buffer: Buffer,
    preset_buffer: Buffer,
    compact_indices_buffer: Buffer,
    counters_buffer: Buffer,
    dispatch_buffer: Buffer,
}

fn shader(device: &Device, label: &str, source: String) -> ShaderModule {
    device.create_shader_module(ShaderModuleDescriptor {
        label: Some(label),
        source: ShaderSource::Wgsl(Cow::Owned(source)),
    })
}

fn compute_pipeline(
    device: &Device,
    label: &str,
    layout: &PipelineLayout,
    module: &ShaderModule,
    entry: &str,
) -> ComputePipeline {
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn build(gpu: &Gpu, output_format: TextureFormat) -> Resources {
    let device = &gpu.device;
    let hdr_texture = device.create_texture(&TextureDescriptor {
        label: Some("test hdr"),
        size: Extent3d {
            width: HDR_TARGET_WIDTH,
            height: HDR_TARGET_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let hdr_view = hdr_texture.create_view(&TextureViewDescriptor::default());

    let make_bloom = |label: &str| {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: BLOOM_TARGET_WIDTH,
                height: BLOOM_TARGET_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        texture.create_view(&TextureViewDescriptor::default())
    };
    let bloom_a_view = make_bloom("bloom a");
    let bloom_b_view = make_bloom("bloom b");

    let globals_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("globals"),
        entries: &[
            uniform_entry(GLOBAL_FRAME, size_of::<FrameUniforms>() as u64),
            uniform_entry(GLOBAL_PRESET, size_of::<BlackHolePreset>() as u64),
        ],
    });
    let ray_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("ray"),
        entries: &[
            storage_entry(RAY_COMPACT_INDICES, None),
            storage_entry(RAY_COUNTERS, Some(16)),
            storage_entry(RAY_DISPATCH_ARGS, Some(16)),
            storage_texture_entry(RAY_HDR_OUT),
        ],
    });
    let geodesic_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("geodesic"),
        entries: &[
            storage_entry(RAY_COMPACT_INDICES, None),
            storage_entry(RAY_COUNTERS, Some(16)),
            storage_texture_entry(RAY_HDR_OUT),
        ],
    });
    let bloom_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("bloom"),
        entries: &[
            sampled_texture_entry(BLOOM_SRC_TEXTURE, ShaderStages::COMPUTE),
            storage_texture_entry(BLOOM_DST_TEXTURE),
        ],
    });
    let tonemap_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("tonemap"),
        entries: &[
            sampled_texture_entry(TONEMAP_HDR_TEXTURE, ShaderStages::FRAGMENT),
            sampled_texture_entry(TONEMAP_BLOOM_TEXTURE, ShaderStages::FRAGMENT),
            BindGroupLayoutEntry {
                binding: TONEMAP_SAMPLER,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let ray_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("ray pipeline layout"),
        bind_group_layouts: &[&globals_layout, &ray_layout],
        push_constant_ranges: &[],
    });
    let geodesic_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("geodesic pipeline layout"),
        bind_group_layouts: &[&globals_layout, &geodesic_layout],
        push_constant_ranges: &[],
    });
    let bloom_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("bloom pipeline layout"),
        bind_group_layouts: &[&globals_layout, &bloom_layout],
        push_constant_ranges: &[],
    });
    let tonemap_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("tonemap pipeline layout"),
        bind_group_layouts: &[&globals_layout, &tonemap_layout],
        push_constant_ranges: &[],
    });

    let compact_8_module = shader(device, "compact 8", shaders::compact_source(WG_8X8));
    let geodesic_8_module = shader(device, "geodesic 8", shaders::geodesic_source(WG_8X8));
    let compact_16_module = shader(device, "compact 16", shaders::compact_source(WG_16X16));
    let geodesic_16_module = shader(device, "geodesic 16", shaders::geodesic_source(WG_16X16));
    let compact_8 = compute_pipeline(
        device,
        "compact 8",
        &ray_pipeline_layout,
        &compact_8_module,
        "compact_main",
    );
    let finalize = compute_pipeline(
        device,
        "finalize",
        &ray_pipeline_layout,
        &compact_8_module,
        "finalize_main",
    );
    let geodesic_8 = compute_pipeline(
        device,
        "geodesic 8",
        &geodesic_pipeline_layout,
        &geodesic_8_module,
        "geodesic_main",
    );
    let compact_16 = compute_pipeline(
        device,
        "compact 16",
        &ray_pipeline_layout,
        &compact_16_module,
        "compact_main",
    );
    let geodesic_16 = compute_pipeline(
        device,
        "geodesic 16",
        &geodesic_pipeline_layout,
        &geodesic_16_module,
        "geodesic_main",
    );

    let bloom_module = shader(device, "bloom", shaders::bloom_source());
    let bloom_h = compute_pipeline(
        device,
        "bloom h",
        &bloom_pipeline_layout,
        &bloom_module,
        "bloom_horizontal",
    );
    let bloom_v = compute_pipeline(
        device,
        "bloom v",
        &bloom_pipeline_layout,
        &bloom_module,
        "bloom_vertical",
    );

    let tonemap_module = shader(device, "tonemap", shaders::tonemap_source());
    let tonemap = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("tonemap"),
        layout: Some(&tonemap_pipeline_layout),
        vertex: VertexState {
            module: &tonemap_module,
            entry_point: Some("vs_main"),
            compilation_options: PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module: &tonemap_module,
            entry_point: Some("fs_main"),
            compilation_options: PipelineCompilationOptions::default(),
            targets: &[Some(ColorTargetState {
                format: output_format,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    });

    let frame_buffer = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("frame"),
        contents: bytes_of(&FrameUniforms::default()),
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    });
    let preset_buffer = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("preset"),
        contents: bytes_of(&BlackHolePreset::default()),
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    });
    let compact_indices_buffer = device.create_buffer(&BufferDescriptor {
        label: Some("indices"),
        size: MAX_PIXELS as u64 * 4,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let counters_buffer = device.create_buffer(&BufferDescriptor {
        label: Some("counters"),
        size: 16,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let dispatch_buffer = device.create_buffer(&BufferDescriptor {
        label: Some("dispatch"),
        size: 16,
        usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let globals_bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("globals bg"),
        layout: &globals_layout,
        entries: &[
            BindGroupEntry {
                binding: GLOBAL_FRAME,
                resource: frame_buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: GLOBAL_PRESET,
                resource: preset_buffer.as_entire_binding(),
            },
        ],
    });
    let ray_bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("ray bg"),
        layout: &ray_layout,
        entries: &[
            BindGroupEntry {
                binding: RAY_COMPACT_INDICES,
                resource: compact_indices_buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: RAY_COUNTERS,
                resource: counters_buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: RAY_DISPATCH_ARGS,
                resource: dispatch_buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: RAY_HDR_OUT,
                resource: BindingResource::TextureView(&hdr_view),
            },
        ],
    });
    let geodesic_bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("geodesic bg"),
        layout: &geodesic_layout,
        entries: &[
            BindGroupEntry {
                binding: RAY_COMPACT_INDICES,
                resource: compact_indices_buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: RAY_COUNTERS,
                resource: counters_buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: RAY_HDR_OUT,
                resource: BindingResource::TextureView(&hdr_view),
            },
        ],
    });
    let bloom_h_bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("bloom h bg"),
        layout: &bloom_layout,
        entries: &[
            BindGroupEntry {
                binding: BLOOM_SRC_TEXTURE,
                resource: BindingResource::TextureView(&hdr_view),
            },
            BindGroupEntry {
                binding: BLOOM_DST_TEXTURE,
                resource: BindingResource::TextureView(&bloom_a_view),
            },
        ],
    });
    let bloom_v_bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("bloom v bg"),
        layout: &bloom_layout,
        entries: &[
            BindGroupEntry {
                binding: BLOOM_SRC_TEXTURE,
                resource: BindingResource::TextureView(&bloom_a_view),
            },
            BindGroupEntry {
                binding: BLOOM_DST_TEXTURE,
                resource: BindingResource::TextureView(&bloom_b_view),
            },
        ],
    });
    let sampler = device.create_sampler(&SamplerDescriptor {
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        address_mode_w: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: FilterMode::Nearest,
        ..Default::default()
    });
    let tonemap_bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("tonemap bg"),
        layout: &tonemap_layout,
        entries: &[
            BindGroupEntry {
                binding: TONEMAP_HDR_TEXTURE,
                resource: BindingResource::TextureView(&hdr_view),
            },
            BindGroupEntry {
                binding: TONEMAP_BLOOM_TEXTURE,
                resource: BindingResource::TextureView(&bloom_b_view),
            },
            BindGroupEntry {
                binding: TONEMAP_SAMPLER,
                resource: BindingResource::Sampler(&sampler),
            },
        ],
    });

    Resources {
        hdr_view,
        bloom_a_view,
        bloom_b_view,
        globals_layout,
        globals_bind_group,
        ray_layout,
        ray_bind_group,
        geodesic_bind_group,
        bloom_layout,
        bloom_h_bind_group,
        bloom_v_bind_group,
        tonemap_layout,
        tonemap_bind_group,
        compact_8,
        finalize,
        geodesic_8,
        compact_16,
        geodesic_16,
        bloom_h,
        bloom_v,
        tonemap,
        frame_buffer,
        preset_buffer,
        compact_indices_buffer,
        counters_buffer,
        dispatch_buffer,
    }
}

struct RenderResult {
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    counters: [u32; 4],
}

fn render_frame(
    gpu: &Gpu,
    res: &Resources,
    tier: &Tier,
    preset: &BlackHolePreset,
    wg: WorkgroupSize,
    use_compaction: bool,
    time_seconds: f32,
) -> RenderResult {
    let device = &gpu.device;
    let queue = &gpu.queue;
    let tw = tier.width;
    let th = tier.height;
    let aspect = tw as f32 / th as f32;
    let camera = OrbitCamera::new(preset.camera_distance);
    let pose = camera.pose();
    let cam_distance = preset.camera_distance;
    let escape_radius = (cam_distance * 1.6)
        .max(preset.r_out * 2.5)
        .max(12.0 * preset.rs);

    let mut frame = FrameUniforms::default();
    frame.cam_pos = [
        pose.position[0],
        pose.position[1],
        pose.position[2],
        time_seconds,
    ];
    frame.cam_right = [
        pose.right[0],
        pose.right[1],
        pose.right[2],
        pose.tan_half_fov_y,
    ];
    frame.cam_up = [pose.up[0], pose.up[1], pose.up[2], aspect];
    frame.cam_forward = [pose.forward[0], pose.forward[1], pose.forward[2], 0.0];
    frame.viewport = [tw as f32, th as f32, 1.0 / tw as f32, 1.0 / th as f32];
    frame.target = [HDR_TARGET_WIDTH as f32, HDR_TARGET_HEIGHT as f32, 0.0, 0.0];
    frame.params = [time_seconds, 0.0, 0.11, escape_radius];
    frame.flags = [if use_compaction { 1 } else { 0 }, 96, 256, wg.area()];
    frame.extra = [tw as f32, th as f32, aspect, 1.0];

    queue.write_buffer(&res.frame_buffer, 0, bytes_of(&frame));
    queue.write_buffer(&res.preset_buffer, 0, bytes_of(preset));

    let output = device.create_texture(&TextureDescriptor {
        label: Some("test output"),
        size: Extent3d {
            width: tw,
            height: th,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output_view = output.create_view(&TextureViewDescriptor::default());

    let bytes_per_row = ((tw * 4 + 255) / 256) * 256;
    let readback = device.create_buffer(&BufferDescriptor {
        label: Some("readback"),
        size: (bytes_per_row * th) as u64,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let counter_readback = device.create_buffer(&BufferDescriptor {
        label: Some("counter readback"),
        size: 16,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    let compact_pipeline = if wg == WG_16X16 {
        &res.compact_16
    } else {
        &res.compact_8
    };
    let geodesic_pipeline = if wg == WG_16X16 {
        &res.geodesic_16
    } else {
        &res.geodesic_8
    };

    if use_compaction {
        encoder.clear_buffer(&res.counters_buffer, 0, None);
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            cpass.set_pipeline(compact_pipeline);
            cpass.set_bind_group(0, &res.globals_bind_group, &[]);
            cpass.set_bind_group(1, &res.ray_bind_group, &[]);
            let [gx, gy, _] = dispatch_2d(tw, th, wg);
            cpass.dispatch_workgroups(gx, gy, 1);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            cpass.set_pipeline(&res.finalize);
            cpass.set_bind_group(0, &res.globals_bind_group, &[]);
            cpass.set_bind_group(1, &res.ray_bind_group, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            cpass.set_pipeline(geodesic_pipeline);
            cpass.set_bind_group(0, &res.globals_bind_group, &[]);
            cpass.set_bind_group(1, &res.geodesic_bind_group, &[]);
            cpass.dispatch_workgroups_indirect(&res.dispatch_buffer, 0);
        }
    } else {
        encoder.clear_buffer(&res.counters_buffer, 0, None);
        let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        cpass.set_pipeline(geodesic_pipeline);
        cpass.set_bind_group(0, &res.globals_bind_group, &[]);
        cpass.set_bind_group(1, &res.geodesic_bind_group, &[]);
        let [gx, gy, _] = dispatch_2d(tw, th, wg);
        cpass.dispatch_workgroups(gx, gy, 1);
    }

    let bw = (tw + 1) / 2;
    let bh = (th + 1) / 2;
    {
        let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        cpass.set_pipeline(&res.bloom_h);
        cpass.set_bind_group(0, &res.globals_bind_group, &[]);
        cpass.set_bind_group(1, &res.bloom_h_bind_group, &[]);
        let [bx, by, _] = dispatch_2d(bw, bh, WG_8X8);
        cpass.dispatch_workgroups(bx, by, 1);
    }
    {
        let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        cpass.set_pipeline(&res.bloom_v);
        cpass.set_bind_group(0, &res.globals_bind_group, &[]);
        cpass.set_bind_group(1, &res.bloom_v_bind_group, &[]);
        let [bx, by, _] = dispatch_2d(bw, bh, WG_8X8);
        cpass.dispatch_workgroups(bx, by, 1);
    }

    {
        let mut rpass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("tonemap"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &output_view,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rpass.set_pipeline(&res.tonemap);
        rpass.set_bind_group(0, &res.globals_bind_group, &[]);
        rpass.set_bind_group(1, &res.tonemap_bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }

    encoder.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture: &output,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        TexelCopyBufferInfo {
            buffer: &readback,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(th),
            },
        },
        Extent3d {
            width: tw,
            height: th,
            depth_or_array_layers: 1,
        },
    );
    encoder.copy_buffer_to_buffer(&res.counters_buffer, 0, &counter_readback, 0, 16);

    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    slice.map_async(MapMode::Read, |_| {});
    let cslice = counter_readback.slice(..);
    cslice.map_async(MapMode::Read, |_| {});
    device.poll(Maintain::Wait);

    let mut pixels = Vec::with_capacity((bytes_per_row * th) as usize);
    {
        let view = slice.get_mapped_range();
        pixels.extend_from_slice(&view);
    }
    let mut counters = [0u32; 4];
    {
        let view = cslice.get_mapped_range();
        let bytes: &[u8] = &view;
        for (i, c) in counters.iter_mut().enumerate() {
            *c = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        }
    }
    readback.unmap();
    counter_readback.unmap();

    RenderResult {
        pixels,
        width: tw,
        height: th,
        counters,
    }
}

fn image_stats(result: &RenderResult) -> (f32, f32, u32, u32) {
    let bpr = ((result.width * 4 + 255) / 256) * 256;
    let mut sum = 0.0f64;
    let mut max = 0u8;
    let mut bright = 0u32;
    let mut nonblack = 0u32;
    for y in 0..result.height {
        for x in 0..result.width {
            let i = (y * bpr + x * 4) as usize;
            let r = result.pixels[i];
            let g = result.pixels[i + 1];
            let b = result.pixels[i + 2];
            let lum = (r as u32 + g as u32 + b as u32) / 3;
            sum += lum as f64;
            max = max.max(r.max(g).max(b));
            if lum > 8 {
                nonblack += 1;
            }
            if lum > 128 {
                bright += 1;
            }
        }
    }
    let n = (result.width * result.height) as f64;
    ((sum / n) as f32, max as f32, nonblack, bright)
}

fn write_ppm(result: &RenderResult, path: &str) {
    let bpr = ((result.width * 4 + 255) / 256) * 256;
    let mut out = Vec::with_capacity(32 + (result.width * result.height * 3) as usize);
    out.extend_from_slice(format!("P6\n{} {}\n255\n", result.width, result.height).as_bytes());
    for y in 0..result.height {
        for x in 0..result.width {
            let i = (y * bpr + x * 4) as usize;
            out.push(result.pixels[i]);
            out.push(result.pixels[i + 1]);
            out.push(result.pixels[i + 2]);
        }
    }
    std::fs::write(path, out).expect("write ppm");
}

#[test]
fn offscreen_pipeline_renders_on_native_vulkan() {
    let instance = Instance::new(&InstanceDescriptor {
        backends: Backends::VULKAN,
        ..Default::default()
    });
    let adapter = match pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    })) {
        Some(adapter) => adapter,
        None => {
            eprintln!("skipping native pipeline test: no Vulkan adapter available");
            return;
        }
    };
    let info = adapter.get_info();
    eprintln!(
        "native pipeline test adapter: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );
    let (device, queue) = pollster::block_on(adapter.request_device(
        &DeviceDescriptor {
            label: Some("native test device"),
            required_features: Features::empty(),
            required_limits: Limits::default(),
            memory_hints: MemoryHints::Performance,
        },
        None,
    ))
    .expect("request device");
    let gpu = Gpu { device, queue };
    let preset = BlackHolePreset::default();
    let resources = build(&gpu, TextureFormat::Rgba8UnormSrgb);

    // 8x8 compaction path at a small tier (fast on software Vulkan).
    let small_tier = TIERS[6]; // 480p @ 30, 854x480
    let compact = render_frame(&gpu, &resources, &small_tier, &preset, WG_8X8, true, 1.5);
    let (mean, max, nonblack, bright) = image_stats(&compact);
    eprintln!(
        "8x8 compact 854x480: mean={mean:.2} max={max:.0} nonblack={nonblack} bright={bright} counters={:?}",
        compact.counters
    );
    assert!(max > 32.0, "image is unexpectedly dark");
    assert!(nonblack > 1000, "image has too few lit pixels");
    let total = pixels(small_tier.width, small_tier.height);
    assert_eq!(
        compact.counters[0] + compact.counters[1] + compact.counters[2],
        total,
        "every pixel must be classified exactly once"
    );
    assert_eq!(
        compact.counters[3], 0,
        "reserved counter slot must stay unused"
    );
    write_ppm(&compact, "/tmp/opencode/blackhole_854x480.ppm");

    // 16x16 compaction path on the same tier.
    let compact16 = render_frame(&gpu, &resources, &small_tier, &preset, WG_16X16, true, 1.5);
    let (mean16, max16, nonblack16, _) = image_stats(&compact16);
    eprintln!(
        "16x16 compact 854x480: mean={mean16:.2} max={max16:.0} nonblack={nonblack16} counters={:?}",
        compact16.counters
    );
    assert!(max16 > 32.0);
    assert_eq!(
        compact16.counters[0] + compact16.counters[1] + compact16.counters[2],
        total
    );

    // Direct (compaction bypassed) path on a non-divisible tier at 8x8.
    let tiny_tier = TIERS[2]; // 240p @ 30, 426x240
    let direct = render_frame(&gpu, &resources, &tiny_tier, &preset, WG_8X8, false, 1.5);
    let (mean_d, max_d, nonblack_d, _) = image_stats(&direct);
    eprintln!("8x8 direct 426x240: mean={mean_d:.2} max={max_d:.0} nonblack={nonblack_d}");
    assert!(max_d > 32.0);
    assert!(nonblack_d > 500);
    write_ppm(&direct, "/tmp/opencode/blackhole_426x240.ppm");

    // A 1080p frame for visual inspection when a real GPU is present. On
    // software Vulkan this is still acceptable for a one-off check.
    let full_tier = TIERS[12];
    let full = render_frame(&gpu, &resources, &full_tier, &preset, WG_8X8, true, 1.5);
    let (mean_f, max_f, nonblack_f, bright_f) = image_stats(&full);
    eprintln!(
        "8x8 compact 1920x1080: mean={mean_f:.2} max={max_f:.0} nonblack={nonblack_f} bright={bright_f} counters={:?}",
        full.counters
    );
    assert!(max_f > 32.0);
    write_ppm(&full, "/tmp/opencode/blackhole_1920x1080.ppm");

    let _ = (
        &resources.hdr_view,
        &resources.bloom_a_view,
        &resources.bloom_b_view,
        &resources.globals_layout,
        &resources.ray_layout,
        &resources.bloom_layout,
        &resources.tonemap_layout,
        &resources.compact_indices_buffer,
        &resources.dispatch_buffer,
    );
}
