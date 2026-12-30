//! WebGPU setup and frame encoding for the blackhole renderer.
//!
//! All hot-path GPU resources are allocated once at startup. The 4K HDR target
//! is pre-allocated and quality changes only alter the active viewport. The
//! frame loop never waits on the GPU.

use std::borrow::Cow;
use std::cell::RefCell;
use std::mem::size_of;
use std::num::NonZeroU64;
use std::rc::Rc;

use bytemuck::bytes_of;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;

use crate::adaptive::Tier;
use crate::camera::CameraPose;
use crate::gpu_telemetry::{
    CounterRing, FeatureReport, ProbeReadback, ProbeState, SharedGpu, SharedGpuState, TimestampRing,
};
use crate::layout::*;
use crate::preset::BlackHolePreset;
use crate::shaders;
use crate::workgroup::{dispatch_2d, pixels, WorkgroupSize, WG_16X16, WG_8X8};

/// Below or at this pixel count the extra coarse pass, finalize pass, and
/// indirect dispatch cost more than the fine steps compaction saves, so the
/// geodesic shader runs as a direct 2D tile dispatch instead. With the
/// adaptive radius-dependent fine step the direct path is faster and more
/// accurate at every supported tier through 4K; the compaction path remains
/// built and validated by the native tests. Strict `>` means 4K itself also
/// bypasses.
pub const COMPACTION_BYPASS_PIXELS: u32 = crate::layout::MAX_PIXELS;

const COARSE_MAX_STEPS: u32 = 96;
const FINE_MAX_STEPS: u32 = 256;
const COARSE_STEP_K: f32 = 0.11;
const COUNTER_SAMPLE_INTERVAL: u32 = 15;
const PROBE_FRAME_INDEX: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderStatus {
    Presented,
    Skipped,
}

pub struct Engine {
    device: Device,
    queue: Queue,
    surface: Surface<'static>,
    config: SurfaceConfiguration,
    srgb_surface: bool,
    max_canvas_dimension: u32,

    globals_bind_group: BindGroup,
    ray_bind_group: BindGroup,
    geodesic_bind_group: BindGroup,
    bloom_h_bind_group: BindGroup,
    bloom_v_bind_group: BindGroup,
    tonemap_bind_group: BindGroup,

    compact_8: ComputePipeline,
    geodesic_8: ComputePipeline,
    compact_16: Option<ComputePipeline>,
    geodesic_16: Option<ComputePipeline>,
    finalize: ComputePipeline,
    bloom_h: ComputePipeline,
    bloom_v: ComputePipeline,
    tonemap: RenderPipeline,

    frame_buffer: Buffer,
    preset_buffer: Buffer,
    counters_buffer: Buffer,
    dispatch_buffer: Buffer,

    timestamps: TimestampRing,
    counters_ring: CounterRing,
    probe: Option<ProbeReadback>,
    probe_state: Option<Rc<RefCell<ProbeState>>>,
    probe_handled: bool,
    active_wg: WorkgroupSize,
    shared: SharedGpu,

    frame_counter: u32,
}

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

fn create_layout(
    device: &Device,
    label: &str,
    entries: &[BindGroupLayoutEntry],
) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn create_pipeline_layout(
    device: &Device,
    label: &str,
    layouts: &[&BindGroupLayout],
) -> PipelineLayout {
    device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: layouts,
        push_constant_ranges: &[],
    })
}

fn shader_module(device: &Device, label: &str, source: String) -> ShaderModule {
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
    entry_point: &str,
) -> ComputePipeline {
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: PipelineCompilationOptions::default(),
        cache: None,
    })
}

impl Engine {
    pub async fn new(
        canvas: web_sys::HtmlCanvasElement,
        initial_preset: &BlackHolePreset,
    ) -> Result<Self, String> {
        let instance = Instance::new(&InstanceDescriptor::default());
        let surface = instance
            .create_surface(SurfaceTarget::Canvas(canvas))
            .map_err(|e| format!("Could not create a WebGPU canvas surface: {e}"))?;

        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "No compatible WebGPU adapter was found.".to_string())?;

        let adapter_features = adapter.features();
        let mut wanted = Features::empty();
        let timestamp_query = adapter_features.contains(Features::TIMESTAMP_QUERY);
        if timestamp_query {
            wanted |= Features::TIMESTAMP_QUERY;
        }
        if adapter_features.contains(Features::SHADER_F16) {
            wanted |= Features::SHADER_F16;
        }
        if adapter_features.contains(Features::SUBGROUP) {
            wanted |= Features::SUBGROUP;
        }

        let make_desc = |features: Features| DeviceDescriptor {
            label: Some("blackhole device"),
            required_features: features,
            required_limits: Limits::default(),
            memory_hints: MemoryHints::Performance,
        };

        let (device, queue) = match adapter.request_device(&make_desc(wanted), None).await {
            Ok(pair) => pair,
            Err(_) => {
                // Keep timestamp queries if optional f16/subgroup negotiation
                // was what failed; the adaptive controller depends on them.
                let mut fallback_features = Features::empty();
                if timestamp_query {
                    fallback_features |= Features::TIMESTAMP_QUERY;
                }
                let retry = adapter
                    .request_device(&make_desc(fallback_features), None)
                    .await;
                match retry {
                    Ok(pair) => pair,
                    Err(_) if timestamp_query => adapter
                        .request_device(&make_desc(Features::empty()), None)
                        .await
                        .map_err(|e| format!("WebGPU device request failed: {e}"))?,
                    Err(e) => return Err(format!("WebGPU device request failed: {e}")),
                }
            }
        };

        let enabled = device.features();
        let limits = device.limits();
        let supports_16 = WorkgroupSize::allow_16x16(
            limits.max_compute_invocations_per_workgroup,
            limits.max_compute_workgroup_size_x,
            limits.max_compute_workgroup_size_y,
        );
        let timestamps_enabled = enabled.contains(Features::TIMESTAMP_QUERY);

        device.set_device_lost_callback(|_reason, _message| {
            crate::platform::show_device_lost();
        });

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "The canvas surface reports no supported formats.".to_string())?;
        let srgb_surface = format.is_srgb();
        let mut config = surface
            .get_default_config(&adapter, 1, 1)
            .ok_or_else(|| "The canvas surface is not compatible with this adapter.".to_string())?;
        config.format = format;
        config.present_mode = PresentMode::Fifo;
        // Keep only a single frame of present latency where supported. This
        // reduces touch/orbit input lag and makes frame pacing/backpressure
        // reflect GPU load more promptly on mobile drivers (notably Safari).
        config.desired_maximum_frame_latency = 1;
        config.usage = TextureUsages::RENDER_ATTACHMENT;
        if let Some(alpha) = caps.alpha_modes.first() {
            config.alpha_mode = *alpha;
        }
        surface.configure(&device, &config);

        let info = adapter.get_info();
        let shared: SharedGpu = Rc::new(RefCell::new(SharedGpuState::default()));
        {
            let mut state = shared.borrow_mut();
            state.features = FeatureReport {
                timestamp_query: timestamps_enabled,
                shader_f16: enabled.contains(Features::SHADER_F16),
                subgroups: enabled.contains(Features::SUBGROUP),
                supports_16x16: supports_16,
                probe_ran: false,
                adapter_name: info.name,
                backend: format!("{:?}", info.backend),
            };
        }

        device.push_error_scope(ErrorFilter::Validation);

        // Pre-allocated 4K HDR target and half-resolution bloom ping-pong pair.
        let hdr_texture = device.create_texture(&TextureDescriptor {
            label: Some("hdr 4k target"),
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

        let globals_layout = create_layout(
            &device,
            "globals layout",
            &[
                uniform_entry(GLOBAL_FRAME, size_of::<FrameUniforms>() as u64),
                uniform_entry(GLOBAL_PRESET, size_of::<BlackHolePreset>() as u64),
            ],
        );
        let ray_layout = create_layout(
            &device,
            "ray layout",
            &[
                storage_entry(RAY_COMPACT_INDICES, None),
                storage_entry(RAY_COUNTERS, Some(16)),
                storage_entry(RAY_DISPATCH_ARGS, Some(16)),
                storage_texture_entry(RAY_HDR_OUT),
            ],
        );
        // The geodesic pass reads compact_indices and counters and writes HDR.
        // It deliberately omits dispatch_args so the indirect buffer is never
        // bound as storage in the same dispatch that consumes it as INDIRECT.
        let geodesic_layout = create_layout(
            &device,
            "geodesic layout",
            &[
                storage_entry(RAY_COMPACT_INDICES, None),
                storage_entry(RAY_COUNTERS, Some(16)),
                storage_texture_entry(RAY_HDR_OUT),
            ],
        );
        let bloom_layout = create_layout(
            &device,
            "bloom layout",
            &[
                sampled_texture_entry(BLOOM_SRC_TEXTURE, ShaderStages::COMPUTE),
                storage_texture_entry(BLOOM_DST_TEXTURE),
            ],
        );
        let tonemap_layout = create_layout(
            &device,
            "tonemap layout",
            &[
                sampled_texture_entry(TONEMAP_HDR_TEXTURE, ShaderStages::FRAGMENT),
                sampled_texture_entry(TONEMAP_BLOOM_TEXTURE, ShaderStages::FRAGMENT),
                BindGroupLayoutEntry {
                    binding: TONEMAP_SAMPLER,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        );

        let ray_pipeline_layout = create_pipeline_layout(
            &device,
            "ray pipeline layout",
            &[&globals_layout, &ray_layout],
        );
        let geodesic_pipeline_layout = create_pipeline_layout(
            &device,
            "geodesic pipeline layout",
            &[&globals_layout, &geodesic_layout],
        );
        let bloom_pipeline_layout = create_pipeline_layout(
            &device,
            "bloom pipeline layout",
            &[&globals_layout, &bloom_layout],
        );
        let tonemap_pipeline_layout = create_pipeline_layout(
            &device,
            "tonemap pipeline layout",
            &[&globals_layout, &tonemap_layout],
        );

        let compact_8_module =
            shader_module(&device, "compact 8x8", shaders::compact_source(WG_8X8));
        let geodesic_8_module =
            shader_module(&device, "geodesic 8x8", shaders::geodesic_source(WG_8X8));
        let compact_8 = compute_pipeline(
            &device,
            "compact 8x8 pipeline",
            &ray_pipeline_layout,
            &compact_8_module,
            "compact_main",
        );
        let finalize = compute_pipeline(
            &device,
            "finalize pipeline",
            &ray_pipeline_layout,
            &compact_8_module,
            "finalize_main",
        );
        let geodesic_8 = compute_pipeline(
            &device,
            "geodesic 8x8 pipeline",
            &geodesic_pipeline_layout,
            &geodesic_8_module,
            "geodesic_main",
        );

        let (compact_16, geodesic_16) = if supports_16 && timestamps_enabled {
            let compact_16_module =
                shader_module(&device, "compact 16x16", shaders::compact_source(WG_16X16));
            let geodesic_16_module = shader_module(
                &device,
                "geodesic 16x16",
                shaders::geodesic_source(WG_16X16),
            );
            let c = compute_pipeline(
                &device,
                "compact 16x16 pipeline",
                &ray_pipeline_layout,
                &compact_16_module,
                "compact_main",
            );
            let g = compute_pipeline(
                &device,
                "geodesic 16x16 pipeline",
                &geodesic_pipeline_layout,
                &geodesic_16_module,
                "geodesic_main",
            );
            (Some(c), Some(g))
        } else {
            (None, None)
        };

        let bloom_module = shader_module(&device, "bloom", shaders::bloom_source());
        let bloom_h = compute_pipeline(
            &device,
            "bloom horizontal",
            &bloom_pipeline_layout,
            &bloom_module,
            "bloom_horizontal",
        );
        let bloom_v = compute_pipeline(
            &device,
            "bloom vertical",
            &bloom_pipeline_layout,
            &bloom_module,
            "bloom_vertical",
        );

        let tonemap_module = shader_module(&device, "tonemap", shaders::tonemap_source());
        let tonemap = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("tonemap pipeline"),
            layout: Some(&tonemap_pipeline_layout),
            vertex: VertexState {
                module: &tonemap_module,
                entry_point: Some("vs_main"),
                compilation_options: PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: &tonemap_module,
                entry_point: Some("fs_main"),
                compilation_options: PipelineCompilationOptions::default(),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let frame_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("frame uniforms"),
            contents: bytes_of(&FrameUniforms::default()),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let preset_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("preset uniforms"),
            contents: bytes_of(initial_preset),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });
        let compact_indices_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("compact indices"),
            size: MAX_PIXELS as u64 * 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let counters_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("counters"),
            size: COUNTER_COUNT as u64 * 4,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dispatch_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("dispatch args"),
            size: size_of::<DispatchArgs>() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let globals_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("globals bind group"),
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
            label: Some("ray bind group"),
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
            label: Some("geodesic bind group"),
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
            label: Some("bloom horizontal bind group"),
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
            label: Some("bloom vertical bind group"),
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
        let linear_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("linear clamp sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Nearest,
            ..Default::default()
        });
        let tonemap_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("tonemap bind group"),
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
                    resource: BindingResource::Sampler(&linear_sampler),
                },
            ],
        });

        let validation = device.pop_error_scope().await;
        if let Some(error) = validation {
            return Err(format!("WebGPU validation failed during init: {error}"));
        }

        let timestamps = TimestampRing::new(&device, &queue, timestamps_enabled, shared.clone());
        let counters_ring = CounterRing::new(&device, shared.clone());
        let (probe, probe_state) = if compact_16.is_some() && timestamps.enabled() {
            let readback = ProbeReadback::new(&device, shared.clone());
            let state = readback.state();
            (Some(readback), Some(state))
        } else {
            (None, None)
        };

        let max_canvas_dimension = limits.max_texture_dimension_2d.max(1);

        Ok(Self {
            device,
            queue,
            surface,
            config,
            srgb_surface,
            max_canvas_dimension,
            globals_bind_group,
            ray_bind_group,
            geodesic_bind_group,
            bloom_h_bind_group,
            bloom_v_bind_group,
            tonemap_bind_group,
            compact_8,
            geodesic_8,
            compact_16,
            geodesic_16,
            finalize,
            bloom_h,
            bloom_v,
            tonemap,
            frame_buffer,
            preset_buffer,
            counters_buffer,
            dispatch_buffer,
            timestamps,
            counters_ring,
            probe,
            probe_state,
            probe_handled: false,
            active_wg: WG_8X8,
            shared,
            frame_counter: 0,
        })
    }

    pub fn shared(&self) -> SharedGpu {
        self.shared.clone()
    }

    pub fn max_canvas_dimension(&self) -> u32 {
        self.max_canvas_dimension
    }

    pub fn active_workgroup(&self) -> WorkgroupSize {
        self.active_wg
    }

    pub fn timestamps_enabled(&self) -> bool {
        self.timestamps.enabled()
    }

    pub fn resize_surface(&mut self, width: u32, height: u32) {
        let max_dim = self.max_canvas_dimension;
        let w = width.clamp(1, max_dim);
        let h = height.clamp(1, max_dim);
        if self.config.width != w || self.config.height != h {
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn poll_probe(&mut self) {
        if self.probe_handled {
            return;
        }
        let Some(state) = self.probe_state.as_ref() else {
            return;
        };
        let decision = state.borrow().prefer_16x16;
        let Some(prefer_16) = decision else {
            return;
        };
        self.probe_handled = true;
        if prefer_16 && self.compact_16.is_some() && self.geodesic_16.is_some() {
            self.active_wg = WG_16X16;
        } else {
            self.active_wg = WG_8X8;
        }
        self.shared.borrow_mut().features.probe_ran = true;
    }

    fn encode_probe(&self, encoder: &mut CommandEncoder, tier: &Tier, probe: &ProbeReadback) {
        if !probe.encode_begin() {
            return;
        }
        let [gx, gy, _] = dispatch_2d(tier.width, tier.height, WG_8X8);
        let [hx, hy, _] = dispatch_2d(tier.width, tier.height, WG_16X16);

        // Two compact passes with 8x8, then two with 16x16. Timestamps bracket
        // each pair so driver launch latency is included consistently.
        for pass in 0..4u32 {
            let (pipeline, gx_i, gy_i) = if pass < 2 {
                (&self.compact_8, gx, gy)
            } else {
                (
                    self.compact_16.as_ref().expect("16x16 pipeline present"),
                    hx,
                    hy,
                )
            };
            encoder.clear_buffer(&self.counters_buffer, 0, None);
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("workgroup probe pass"),
                timestamp_writes: Some(ComputePassTimestampWrites {
                    query_set: probe.query_set(),
                    beginning_of_pass_write_index: match pass {
                        0 => Some(0),
                        2 => Some(2),
                        _ => None,
                    },
                    end_of_pass_write_index: match pass {
                        1 => Some(1),
                        3 => Some(3),
                        _ => None,
                    },
                }),
            });
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, &self.globals_bind_group, &[]);
            cpass.set_bind_group(1, &self.ray_bind_group, &[]);
            cpass.dispatch_workgroups(gx_i, gy_i, 1);
        }
        probe.encode_resolve(encoder);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        pose: CameraPose,
        preset: &BlackHolePreset,
        tier: &Tier,
        canvas_width: u32,
        canvas_height: u32,
        time_seconds: f32,
    ) -> Result<RenderStatus, String> {
        self.poll_probe();
        self.resize_surface(canvas_width, canvas_height);

        let tw = tier.width.max(1);
        let th = tier.height.max(1);
        let aspect = tw as f32 / th as f32;
        let cam_distance = (pose.position[0] * pose.position[0]
            + pose.position[1] * pose.position[1]
            + pose.position[2] * pose.position[2])
            .sqrt();
        let escape_radius = (cam_distance * 1.6)
            .max(preset.r_out * 2.5)
            .max(12.0 * preset.rs);
        let compact = pixels(tw, th) > COMPACTION_BYPASS_PIXELS;
        let frame_index = self.frame_counter;
        self.frame_counter = self.frame_counter.wrapping_add(1);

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
        frame.params = [
            time_seconds,
            frame_index as f32,
            COARSE_STEP_K,
            escape_radius,
        ];
        frame.flags = [
            if compact { 1 } else { 0 },
            COARSE_MAX_STEPS,
            FINE_MAX_STEPS,
            self.active_wg.area(),
        ];
        frame.extra = [
            canvas_width.max(1) as f32,
            canvas_height.max(1) as f32,
            canvas_width.max(1) as f32 / canvas_height.max(1) as f32,
            if self.srgb_surface { 1.0 } else { 0.0 },
        ];

        self.queue
            .write_buffer(&self.frame_buffer, 0, bytes_of(&frame));
        self.queue
            .write_buffer(&self.preset_buffer, 0, bytes_of(preset));

        let output = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(SurfaceError::Lost) | Err(SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return Ok(RenderStatus::Skipped);
            }
            Err(SurfaceError::Timeout) => return Ok(RenderStatus::Skipped),
            Err(SurfaceError::OutOfMemory) => {
                return Err(
                    "The GPU ran out of memory while acquiring a swapchain texture.".to_string(),
                );
            }
            Err(SurfaceError::Other) => return Ok(RenderStatus::Skipped),
        };
        let output_view = output
            .texture
            .create_view(&TextureViewDescriptor::default());

        let ts_slot = self.timestamps.acquire(tier.index);
        let ts_query_set = self.timestamps.query_set();
        let counter_slot = if compact && frame_index.is_multiple_of(COUNTER_SAMPLE_INTERVAL) {
            self.counters_ring.acquire()
        } else {
            None
        };

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("blackhole frame encoder"),
            });

        let use_compaction = compact;
        if use_compaction {
            encoder.clear_buffer(&self.counters_buffer, 0, None);

            let start_writes = match (ts_slot, ts_query_set) {
                (Some(_), Some(qs)) => Some(ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: None,
                }),
                _ => None,
            };
            {
                let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("compact pass"),
                    timestamp_writes: start_writes,
                });
                cpass.set_pipeline(self.compact_for_active());
                cpass.set_bind_group(0, &self.globals_bind_group, &[]);
                cpass.set_bind_group(1, &self.ray_bind_group, &[]);
                let [gx, gy, _] = dispatch_2d(tw, th, self.active_wg);
                cpass.dispatch_workgroups(gx, gy, 1);
            }
            {
                let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("finalize pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.finalize);
                cpass.set_bind_group(0, &self.globals_bind_group, &[]);
                cpass.set_bind_group(1, &self.ray_bind_group, &[]);
                cpass.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                    label: Some("geodesic indirect pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(self.geodesic_for_active());
                cpass.set_bind_group(0, &self.globals_bind_group, &[]);
                cpass.set_bind_group(1, &self.geodesic_bind_group, &[]);
                cpass.dispatch_workgroups_indirect(&self.dispatch_buffer, 0);
            }
        } else {
            let start_writes = match (ts_slot, ts_query_set) {
                (Some(_), Some(qs)) => Some(ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: None,
                }),
                _ => None,
            };
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("geodesic direct pass"),
                timestamp_writes: start_writes,
            });
            cpass.set_pipeline(self.geodesic_for_active());
            cpass.set_bind_group(0, &self.globals_bind_group, &[]);
            cpass.set_bind_group(1, &self.geodesic_bind_group, &[]);
            let [gx, gy, _] = dispatch_2d(tw, th, self.active_wg);
            cpass.dispatch_workgroups(gx, gy, 1);
        }

        let bw = tw.div_ceil(2);
        let bh = th.div_ceil(2);
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("bloom horizontal pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.bloom_h);
            cpass.set_bind_group(0, &self.globals_bind_group, &[]);
            cpass.set_bind_group(1, &self.bloom_h_bind_group, &[]);
            let [bx, by, _] = dispatch_2d(bw, bh, WG_8X8);
            cpass.dispatch_workgroups(bx, by, 1);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("bloom vertical pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.bloom_v);
            cpass.set_bind_group(0, &self.globals_bind_group, &[]);
            cpass.set_bind_group(1, &self.bloom_v_bind_group, &[]);
            let [bx, by, _] = dispatch_2d(bw, bh, WG_8X8);
            cpass.dispatch_workgroups(bx, by, 1);
        }

        {
            let end_writes = match (ts_slot, ts_query_set) {
                (Some(_), Some(qs)) => Some(RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(1),
                }),
                _ => None,
            };
            let mut rpass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("tonemap pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &output_view,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: end_writes,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.tonemap);
            rpass.set_bind_group(0, &self.globals_bind_group, &[]);
            rpass.set_bind_group(1, &self.tonemap_bind_group, &[]);
            rpass.draw(0..3, 0..1);
        }

        if let Some(slot) = counter_slot {
            self.counters_ring
                .encode_copy(&mut encoder, &self.counters_buffer, slot);
        }
        if let Some(slot) = ts_slot {
            self.timestamps.encode_resolve(&mut encoder, slot);
        }

        if frame_index == PROBE_FRAME_INDEX {
            if let Some(probe) = self.probe.as_ref() {
                self.encode_probe(&mut encoder, tier, probe);
            }
        }

        self.queue.submit(Some(encoder.finish()));
        output.present();

        if let Some(slot) = ts_slot {
            self.timestamps.map_slot(slot);
        }
        if let Some(slot) = counter_slot {
            self.counters_ring.map_slot(slot);
        }
        if frame_index == PROBE_FRAME_INDEX {
            if let Some(probe) = self.probe.as_ref() {
                probe.map(self.queue.get_timestamp_period());
            }
        }

        Ok(RenderStatus::Presented)
    }

    fn geodesic_for_active(&self) -> &ComputePipeline {
        if self.active_wg == WG_16X16 {
            if let Some(p) = self.geodesic_16.as_ref() {
                return p;
            }
        }
        &self.geodesic_8
    }

    fn compact_for_active(&self) -> &ComputePipeline {
        if self.active_wg == WG_16X16 {
            if let Some(p) = self.compact_16.as_ref() {
                return p;
            }
        }
        &self.compact_8
    }
}
