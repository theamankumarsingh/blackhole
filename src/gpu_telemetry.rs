//! Asynchronous GPU telemetry. Nothing in this module blocks the frame loop.
//!
//! Timestamp queries resolve into a ring of mapped staging buffers. Counter
//! readbacks use a second ring and are sampled only occasionally. If a slot is
//! still in flight when its turn comes around, that sample is skipped.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use wgpu::*;

use crate::layout::{READBACK_RING_SIZE, TIMESTAMP_QUERY_COUNT};

#[derive(Clone, Debug, Default)]
pub struct FeatureReport {
    pub timestamp_query: bool,
    pub shader_f16: bool,
    pub subgroups: bool,
    pub supports_16x16: bool,
    pub probe_ran: bool,
    pub adapter_name: String,
    pub backend: String,
}

#[derive(Default)]
pub struct SharedGpuState {
    pub gpu_ms: Option<f32>,
    pub gpu_is_timestamp: bool,
    /// Tier index whose frame produced the latest GPU timestamp sample.
    pub gpu_tier_index: Option<usize>,
    /// Incremented whenever a fresh timestamp sample lands.
    pub gpu_sample_seq: u64,
    pub counters: Option<[u32; 4]>,
    pub features: FeatureReport,
}

pub type SharedGpu = Rc<RefCell<SharedGpuState>>;

struct ReadbackSlot {
    buffer: Buffer,
    pending: Rc<Cell<bool>>,
}

fn new_slot(device: &Device, label: &str, size: u64, pending: Rc<Cell<bool>>) -> ReadbackSlot {
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ReadbackSlot { buffer, pending }
}

fn take_slot(slots: &[ReadbackSlot], next_slot: &mut usize) -> Option<usize> {
    for i in 0..slots.len() {
        let idx = (*next_slot + i) % slots.len();
        if !slots[idx].pending.get() {
            slots[idx].pending.set(true);
            *next_slot = (idx + 1) % slots.len();
            return Some(idx);
        }
    }
    None
}

pub struct TimestampRing {
    query_set: Option<QuerySet>,
    resolve_buffer: Option<Buffer>,
    slots: Vec<ReadbackSlot>,
    slot_tiers: Vec<Cell<Option<usize>>>,
    next_slot: usize,
    period_ns: f32,
    shared: SharedGpu,
}

impl TimestampRing {
    pub fn new(device: &Device, queue: &Queue, enabled: bool, shared: SharedGpu) -> Self {
        if !enabled {
            return Self {
                query_set: None,
                resolve_buffer: None,
                slots: Vec::new(),
                slot_tiers: Vec::new(),
                next_slot: 0,
                period_ns: 1.0,
                shared,
            };
        }
        let query_set = device.create_query_set(&QuerySetDescriptor {
            label: Some("frame timestamps"),
            ty: QueryType::Timestamp,
            count: TIMESTAMP_QUERY_COUNT,
        });
        let resolve_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("timestamp resolve"),
            size: 8 * TIMESTAMP_QUERY_COUNT as u64,
            usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut slots = Vec::with_capacity(READBACK_RING_SIZE);
        let mut slot_tiers = Vec::with_capacity(READBACK_RING_SIZE);
        for i in 0..READBACK_RING_SIZE {
            let label = format!("timestamp staging {i}");
            slots.push(new_slot(
                device,
                &label,
                8 * TIMESTAMP_QUERY_COUNT as u64,
                Rc::new(Cell::new(false)),
            ));
            slot_tiers.push(Cell::new(None));
        }
        Self {
            query_set: Some(query_set),
            resolve_buffer: Some(resolve_buffer),
            slots,
            slot_tiers,
            next_slot: 0,
            period_ns: queue.get_timestamp_period(),
            shared,
        }
    }

    pub fn enabled(&self) -> bool {
        self.query_set.is_some()
    }

    pub fn acquire(&mut self, tier_index: usize) -> Option<usize> {
        if self.query_set.is_none() {
            return None;
        }
        let slot = take_slot(&self.slots, &mut self.next_slot)?;
        if let Some(tier) = self.slot_tiers.get(slot) {
            tier.set(Some(tier_index));
        }
        Some(slot)
    }

    pub fn query_set(&self) -> Option<&QuerySet> {
        self.query_set.as_ref()
    }

    pub fn encode_resolve(&self, encoder: &mut CommandEncoder, slot: usize) {
        let (Some(query_set), Some(resolve_buffer), Some(staging)) = (
            self.query_set.as_ref(),
            self.resolve_buffer.as_ref(),
            self.slots.get(slot),
        ) else {
            return;
        };
        encoder.resolve_query_set(query_set, 0..TIMESTAMP_QUERY_COUNT, resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(
            resolve_buffer,
            0,
            &staging.buffer,
            0,
            8 * TIMESTAMP_QUERY_COUNT as u64,
        );
    }

    pub fn map_slot(&self, slot: usize) {
        let Some(staging) = self.slots.get(slot) else {
            return;
        };
        let buffer = staging.buffer.clone();
        let pending = staging.pending.clone();
        let shared = self.shared.clone();
        let period_ns = self.period_ns;
        let size = 8 * TIMESTAMP_QUERY_COUNT as u64;
        let tier_index = self.slot_tiers.get(slot).and_then(|tier| tier.get());

        buffer
            .clone()
            .slice(0..size)
            .map_async(MapMode::Read, move |result| {
                if result.is_ok() {
                    {
                        let view = buffer.slice(0..size).get_mapped_range();
                        let mut bytes = [0u8; 16];
                        bytes.copy_from_slice(&view[..16]);
                        drop(view);
                        let start = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
                        let end = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
                        let ms = end.saturating_sub(start) as f32 * period_ns / 1_000_000.0;
                        if ms.is_finite() {
                            let mut state = shared.borrow_mut();
                            state.gpu_ms = Some(ms);
                            state.gpu_is_timestamp = true;
                            state.gpu_tier_index = tier_index;
                            state.gpu_sample_seq = state.gpu_sample_seq.wrapping_add(1);
                        }
                    }
                }
                buffer.unmap();
                pending.set(false);
            });
    }
}

pub struct CounterRing {
    slots: Vec<ReadbackSlot>,
    next_slot: usize,
    shared: SharedGpu,
}

impl CounterRing {
    pub fn new(device: &Device, shared: SharedGpu) -> Self {
        let mut slots = Vec::with_capacity(READBACK_RING_SIZE);
        for i in 0..READBACK_RING_SIZE {
            let label = format!("counter staging {i}");
            slots.push(new_slot(device, &label, 16, Rc::new(Cell::new(false))));
        }
        Self {
            slots,
            next_slot: 0,
            shared,
        }
    }

    pub fn acquire(&mut self) -> Option<usize> {
        take_slot(&self.slots, &mut self.next_slot)
    }

    pub fn encode_copy(&self, encoder: &mut CommandEncoder, counters: &Buffer, slot: usize) {
        let Some(staging) = self.slots.get(slot) else {
            return;
        };
        encoder.copy_buffer_to_buffer(counters, 0, &staging.buffer, 0, 16);
    }

    pub fn map_slot(&self, slot: usize) {
        let Some(staging) = self.slots.get(slot) else {
            return;
        };
        let buffer = staging.buffer.clone();
        let pending = staging.pending.clone();
        let shared = self.shared.clone();

        buffer
            .clone()
            .slice(0..16)
            .map_async(MapMode::Read, move |result| {
                if result.is_ok() {
                    {
                        let view = buffer.slice(0..16).get_mapped_range();
                        let mut bytes = [0u8; 16];
                        bytes.copy_from_slice(&view[..16]);
                        drop(view);
                        let mut values = [0u32; 4];
                        for (i, value) in values.iter_mut().enumerate() {
                            let start = i * 4;
                            *value =
                                u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
                        }
                        shared.borrow_mut().counters = Some(values);
                    }
                }
                buffer.unmap();
                pending.set(false);
            });
    }
}

/// One-shot startup probe that compares the 8x8 and 16x16 compact shaders.
pub struct ProbeReadback {
    query_set: QuerySet,
    resolve_buffer: Buffer,
    staging_buffer: Buffer,
    pending: Rc<Cell<bool>>,
    state: Rc<RefCell<ProbeState>>,
}

#[derive(Default)]
pub struct ProbeState {
    pub started: bool,
    pub resolved: bool,
    pub prefer_16x16: Option<bool>,
}

impl ProbeReadback {
    pub fn new(device: &Device, shared: SharedGpu) -> Self {
        let query_set = device.create_query_set(&QuerySetDescriptor {
            label: Some("workgroup probe"),
            ty: QueryType::Timestamp,
            count: 4,
        });
        let resolve_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("workgroup probe resolve"),
            size: 32,
            usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pending = Rc::new(Cell::new(false));
        let staging_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("workgroup probe staging"),
            size: 32,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let _ = shared;
        Self {
            query_set,
            resolve_buffer,
            staging_buffer,
            pending,
            state: Rc::new(RefCell::new(ProbeState::default())),
        }
    }

    pub fn state(&self) -> Rc<RefCell<ProbeState>> {
        self.state.clone()
    }

    pub fn encode_begin(&self) -> bool {
        if self.pending.get() {
            return false;
        }
        let mut state = self.state.borrow_mut();
        if state.started {
            return false;
        }
        state.started = true;
        true
    }

    pub fn query_set(&self) -> &QuerySet {
        &self.query_set
    }

    pub fn encode_resolve(&self, encoder: &mut CommandEncoder) {
        encoder.resolve_query_set(&self.query_set, 0..4, &self.resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(&self.resolve_buffer, 0, &self.staging_buffer, 0, 32);
    }

    pub fn map(&self, period_ns: f32) {
        if self.pending.get() {
            return;
        }
        self.pending.set(true);
        let buffer = self.staging_buffer.clone();
        let pending = self.pending.clone();
        let state = self.state.clone();
        buffer
            .clone()
            .slice(0..32)
            .map_async(MapMode::Read, move |result| {
                if result.is_ok() {
                    {
                        let view = buffer.slice(0..32).get_mapped_range();
                        let mut bytes = [0u8; 32];
                        bytes.copy_from_slice(&view[..32]);
                        drop(view);
                        let mut stamps = [0u64; 4];
                        for (i, stamp) in stamps.iter_mut().enumerate() {
                            let start = i * 8;
                            *stamp =
                                u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap());
                        }
                        let ms8 =
                            stamps[1].saturating_sub(stamps[0]) as f32 * period_ns / 1_000_000.0;
                        let ms16 =
                            stamps[3].saturating_sub(stamps[2]) as f32 * period_ns / 1_000_000.0;
                        let mut st = state.borrow_mut();
                        st.resolved = true;
                        if ms8.is_finite() && ms16.is_finite() && ms8 > 0.0 && ms16 > 0.0 {
                            // Require a 3 percent win before switching away from 8x8.
                            st.prefer_16x16 = Some(ms16 < ms8 * 0.97);
                        } else {
                            st.prefer_16x16 = Some(false);
                        }
                    }
                } else {
                    state.borrow_mut().prefer_16x16 = Some(false);
                }
                buffer.unmap();
                pending.set(false);
            });
    }
}
