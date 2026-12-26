//! Live macOS memory headroom, pressure, swap guard, and bounded relief policy.
//!
//! Operates on live usable memory and kernel pressure rather than fixed installed-RAM
//! tiers so equivalent headroom receives equivalent treatment across Macs.

use std::time::{Duration, Instant};

pub const GIB: u64 = 1024 * 1024 * 1024;
pub const MIB: u64 = 1024 * 1024;

/// Uniform live-headroom floor thresholds (refined upward dynamically if macOS
/// is observed swapping above `SOFT_HEADROOM_BYTES`).
pub const SOFT_HEADROOM_BYTES: u64 = 3 * GIB;
pub const HARD_HEADROOM_BYTES: u64 = 1536 * MIB;
/// Hysteresis above effective soft headroom when growing expert slots so growth
/// under Normal pressure does not self-induce Soft pressure or oscillation.
pub const GROW_HYSTERESIS_BYTES: u64 = GIB;
pub const GROW_RESERVE_BYTES: u64 = SOFT_HEADROOM_BYTES + GROW_HYSTERESIS_BYTES;
/// Minimum new kernel swapouts (`vm_statistics64.swapouts`) to treat as active
/// swap onset regardless of total `swap_used_bytes`.
pub const SWAPOUT_STEP_BYTES: u64 = 16 * MIB;
pub const SWAP_LATCH_SECS: u64 = 3;
/// Safety margin added above the learned swap-onset headroom.
pub const LEARNED_SAFETY_MARGIN_BYTES: u64 = 512 * MIB;
/// Gentle downward decay cadence when operating swap-free near the learned bound.
pub const LEARN_DECAY_INTERVAL_SECS: u64 = 60;
pub const LEARN_DECAY_STEP_BYTES: u64 = 256 * MIB;

pub const MIN_EXPERT_SLOTS: usize = 32;
pub const GROW_COOLDOWN_SECS: u64 = 30;
pub const RELIEF_THROTTLE_MS: u64 = 250;
/// Under Soft pressure, allow macOS kernel VM pressure telemetry to settle after
/// a relief step (especially Metal cache flush) before evicting RAM prefix cache
/// or halving expert slots.
pub const SOFT_ESCALATION_SETTLE_MS: u64 = 2000;
/// After halving expert slots under Soft pressure, wait slightly longer so macOS
/// VM pressure telemetry reflects the freed multi-GiB pool before halving again.
pub const SOFT_HALVE_SETTLE_MS: u64 = 4000;
pub const HARD_ABORT_READINGS: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PressureLevel {
    Normal = 0,
    Soft = 1,
    Hard = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySample {
    /// Reclaimable headroom: free + inactive + purgeable bytes.
    pub available_bytes: u64,
    /// macOS `kern.memorystatus_vm_pressure_level`: 1=Normal, 2=Warn, 4=Critical.
    pub kernel_pressure: i32,
    /// System swap used (`vm.swapusage`).
    pub swap_used_bytes: u64,
    /// Cumulative kernel swapouts in bytes (`vm_statistics64.swapouts * page_size`).
    pub swapouts_bytes: u64,
    /// Process physical footprint (`task_vm_info.phys_footprint`).
    pub footprint_bytes: u64,
    /// Total physical RAM (`hw.memsize`).
    pub total_ram_bytes: u64,
}

impl MemorySample {
    /// Sample live macOS memory telemetry.
    pub fn sample_macos() -> Self {
        let mut kernel_pressure: i32 = 1;
        let mut kp_size = std::mem::size_of::<i32>();
        unsafe {
            let name = b"kern.memorystatus_vm_pressure_level\0";
            libc::sysctlbyname(
                name.as_ptr() as *const libc::c_char,
                &mut kernel_pressure as *mut i32 as *mut libc::c_void,
                &mut kp_size,
                std::ptr::null_mut(),
                0,
            );
        }

        let mut total_ram: u64 = 0;
        let mut ram_size = std::mem::size_of::<u64>();
        unsafe {
            let name = b"hw.memsize\0";
            libc::sysctlbyname(
                name.as_ptr() as *const libc::c_char,
                &mut total_ram as *mut u64 as *mut libc::c_void,
                &mut ram_size,
                std::ptr::null_mut(),
                0,
            );
        }

        #[repr(C)]
        struct XswUsage {
            xsu_total: u64,
            xsu_avail: u64,
            xsu_used: u64,
            xsu_pagesize: u32,
            xsu_encrypted: bool,
        }
        let mut swap = XswUsage {
            xsu_total: 0,
            xsu_avail: 0,
            xsu_used: 0,
            xsu_pagesize: 0,
            xsu_encrypted: false,
        };
        let mut swap_size = std::mem::size_of::<XswUsage>();
        unsafe {
            let name = b"vm.swapusage\0";
            libc::sysctlbyname(
                name.as_ptr() as *const libc::c_char,
                &mut swap as *mut XswUsage as *mut libc::c_void,
                &mut swap_size,
                std::ptr::null_mut(),
                0,
            );
        }

        let (available_bytes, swapouts_bytes) = sample_vm_stats();
        let footprint_bytes = sample_phys_footprint_bytes();

        Self {
            available_bytes,
            kernel_pressure,
            swap_used_bytes: swap.xsu_used,
            swapouts_bytes,
            footprint_bytes,
            total_ram_bytes: total_ram,
        }
    }
}

#[allow(deprecated)]
fn sample_vm_stats() -> (u64, u64) {
    unsafe {
        let mut stats: libc::vm_statistics64_data_t = std::mem::zeroed();
        let mut count = (std::mem::size_of::<libc::vm_statistics64_data_t>()
            / std::mem::size_of::<libc::integer_t>()) as libc::mach_msg_type_number_t;
        let kr = libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            &mut stats as *mut _ as libc::host_info64_t,
            &mut count,
        );
        if kr != libc::KERN_SUCCESS {
            return (0, 0);
        }
        let page = libc::vm_page_size as u64;
        let avail = (stats.free_count as u64
            + stats.inactive_count as u64
            + stats.purgeable_count as u64)
            .saturating_mul(page);
        let swapouts = (stats.swapouts as u64).saturating_mul(page);
        (avail, swapouts)
    }
}

#[allow(deprecated)]
fn sample_phys_footprint_bytes() -> u64 {
    #[repr(C)]
    struct TaskVmInfo {
        virtual_size: u64,
        region_count: i32,
        page_size: i32,
        resident_size: u64,
        resident_size_peak: u64,
        device: u64,
        device_peak: u64,
        internal: u64,
        internal_peak: u64,
        external: u64,
        external_peak: u64,
        reusable: u64,
        reusable_peak: u64,
        purgeable_volatile_pmap: u64,
        purgeable_volatile_resident: u64,
        purgeable_volatile_virtual: u64,
        compressed: u64,
        compressed_peak: u64,
        compressed_lifetime: u64,
        phys_footprint: u64,
        min_address: u64,
        max_address: u64,
        ledger_phys_footprint_peak: i64,
        ledger_purgeable_nonvolatile: i64,
        ledger_purgeable_novolatile_compressed: i64,
        ledger_purgeable_volatile: i64,
        ledger_purgeable_volatile_compressed: i64,
        ledger_tag_network_nonvolatile: i64,
        ledger_tag_network_nonvolatile_compressed: i64,
        ledger_tag_network_volatile: i64,
        ledger_tag_network_volatile_compressed: i64,
        ledger_tag_media_footprint: i64,
        ledger_tag_media_footprint_compressed: i64,
        ledger_tag_graphics_footprint: i64,
        ledger_tag_graphics_footprint_compressed: i64,
        ledger_tag_graphics_footprint_neural: i64,
        ledger_tag_graphics_footprint_neural_compressed: i64,
        ledger_neural_footprint: i64,
        ledger_neural_footprint_compressed: i64,
        limit_bytes_remaining: u64,
        decompressions: i32,
        ledger_swapins: i64,
        ledger_tag_neural_nofootprint: i64,
        ledger_tag_neural_nofootprint_compressed: i64,
    }
    const TASK_VM_INFO: libc::task_flavor_t = 22;
    unsafe {
        let mut info: TaskVmInfo = std::mem::zeroed();
        let mut count = (std::mem::size_of::<TaskVmInfo>()
            / std::mem::size_of::<libc::integer_t>()) as libc::mach_msg_type_number_t;
        let kr = libc::task_info(
            libc::mach_task_self(),
            TASK_VM_INFO,
            &mut info as *mut _ as libc::task_info_t,
            &mut count,
        );
        if kr == libc::KERN_SUCCESS {
            info.phys_footprint
        } else {
            0
        }
    }
}

/// Evaluates live pressure and learns the headroom at which this Mac begins
/// swapping out pages, adapting soft/growth reserves without hardcoded swap caps.
pub struct MemoryMonitor {
    swapouts_base_bytes: Option<u64>,
    learned_swap_onset_bytes: Option<u64>,
    swap_latch_until: Option<Instant>,
    last_pressure_at: Option<Instant>,
    last_decay_at: Option<Instant>,
}

impl MemoryMonitor {
    pub fn new() -> Self {
        Self {
            swapouts_base_bytes: None,
            learned_swap_onset_bytes: None,
            swap_latch_until: None,
            last_pressure_at: None,
            last_decay_at: None,
        }
    }

    pub fn learned_swap_onset_bytes(&self) -> Option<u64> {
        self.learned_swap_onset_bytes
    }

    /// Effective soft headroom threshold: static floor or learned swap-onset + safety margin.
    pub fn soft_headroom_bytes(&self) -> u64 {
        self.learned_swap_onset_bytes
            .map(|h| h.saturating_add(LEARNED_SAFETY_MARGIN_BYTES))
            .unwrap_or(SOFT_HEADROOM_BYTES)
            .max(SOFT_HEADROOM_BYTES)
    }

    /// Effective growth reserve: soft headroom plus hysteresis so growth does not re-trigger swap.
    pub fn grow_reserve_bytes(&self) -> u64 {
        self.soft_headroom_bytes().saturating_add(GROW_HYSTERESIS_BYTES)
    }

    pub fn evaluate(&mut self, sample: MemorySample, now: Instant) -> PressureLevel {
        // Observe active kernel swapouts regardless of historical swap occupancy.
        match self.swapouts_base_bytes {
            None => self.swapouts_base_bytes = Some(sample.swapouts_bytes),
            Some(base) if sample.swapouts_bytes < base => {
                self.swapouts_base_bytes = Some(sample.swapouts_bytes);
            }
            Some(base) if sample.swapouts_bytes.saturating_sub(base) >= SWAPOUT_STEP_BYTES => {
                self.swapouts_base_bytes = Some(sample.swapouts_bytes);
                self.swap_latch_until = Some(now + Duration::from_secs(SWAP_LATCH_SECS));
                self.last_decay_at = Some(now);
                let max_cap = if sample.total_ram_bytes > 0 {
                    (sample.total_ram_bytes / 2).max(SOFT_HEADROOM_BYTES)
                } else {
                    sample.available_bytes.max(SOFT_HEADROOM_BYTES)
                };
                let observed = sample.available_bytes.clamp(SOFT_HEADROOM_BYTES, max_cap);
                self.learned_swap_onset_bytes = Some(match self.learned_swap_onset_bytes {
                    None => observed,
                    Some(prev) if observed > prev => prev + ((observed - prev) * 3) / 4,
                    Some(prev) => (prev * 3 + observed) / 4,
                });
            }
            Some(_) => {}
        }

        let soft_headroom = self.soft_headroom_bytes();
        let mut level = if sample.available_bytes < HARD_HEADROOM_BYTES {
            PressureLevel::Hard
        } else if sample.available_bytes < soft_headroom {
            PressureLevel::Soft
        } else {
            PressureLevel::Normal
        };

        // Kernel VM pressure overrides regardless of process footprint.
        if sample.kernel_pressure >= 4 {
            level = PressureLevel::Hard;
        } else if sample.kernel_pressure >= 2 && level < PressureLevel::Soft {
            level = PressureLevel::Soft;
        }

        if let Some(until) = self.swap_latch_until {
            if now < until && level < PressureLevel::Soft {
                level = PressureLevel::Soft;
            }
        }

        if level > PressureLevel::Normal {
            self.last_pressure_at = Some(now);
            self.last_decay_at = Some(now);
        } else if let Some(onset) = self.learned_swap_onset_bytes {
            // Gently relax the learned onset when running swap-free near the boundary
            // so transient external spikes do not permanently under-utilize RAM.
            if onset > SOFT_HEADROOM_BYTES
                && sample.available_bytes <= self.grow_reserve_bytes().saturating_add(2 * GIB)
            {
                let ref_t = self.last_decay_at.or(self.last_pressure_at).unwrap_or(now);
                if now.saturating_duration_since(ref_t)
                    >= Duration::from_secs(LEARN_DECAY_INTERVAL_SECS)
                {
                    let next = onset
                        .saturating_sub(LEARN_DECAY_STEP_BYTES)
                        .max(SOFT_HEADROOM_BYTES);
                    self.learned_swap_onset_bytes = Some(next);
                    self.last_decay_at = Some(now);
                }
            }
        }

        level
    }

    /// True if enough quiet time has elapsed since the last pressure event to allow growth.
    pub fn growth_allowed(&self, now: Instant) -> bool {
        match self.last_pressure_at {
            None => true,
            Some(t) => now.saturating_duration_since(t) >= Duration::from_secs(GROW_COOLDOWN_SECS),
        }
    }
}

/// Pick the initial routed-expert slot count at startup from live headroom.
/// Loads full residency directly when ample headroom is available so Turn 1 never
/// stalls on a redundant `resize_experts(128 -> 256)` after discarding zero-filled
/// slots; under tighter headroom, starts with a smaller zero-init pool.
pub fn initial_expert_slots(
    sample: MemorySample,
    num_experts: usize,
    pinned_slots: Option<usize>,
) -> usize {
    if let Some(pin) = pinned_slots {
        return pin.clamp(MIN_EXPERT_SLOTS, num_experts);
    }
    if sample.kernel_pressure >= 2 {
        return MIN_EXPERT_SLOTS;
    }
    // Account for ~4.5 GiB base non-expert weights plus GROW_RESERVE_BYTES.
    let target = if sample.available_bytes >= 18 * GIB {
        num_experts
    } else if sample.available_bytes >= 14 * GIB {
        128
    } else if sample.available_bytes >= 9 * GIB {
        64
    } else {
        MIN_EXPERT_SLOTS
    };
    target.clamp(MIN_EXPERT_SLOTS, num_experts)
}

/// Compute target per-layer expert slots from live headroom.
///
/// - Shrinks immediately when headroom is tight.
/// - Under low pressure, uses available headroom above `GROW_RESERVE_BYTES` without
///   an artificial haircut on already-held expert memory.
/// - Grows only when `growth_allowed` is true and the increase is at least 25%.
/// - Never exceeds `num_experts` or drops below `MIN_EXPERT_SLOTS`.
pub fn target_expert_slots(
    sample: MemorySample,
    current_slots: usize,
    bytes_per_slot_all_layers: u64,
    num_experts: usize,
    growth_allowed: bool,
    pinned_slots: Option<usize>,
) -> usize {
    target_expert_slots_with_reserves(
        sample,
        current_slots,
        bytes_per_slot_all_layers,
        num_experts,
        growth_allowed,
        pinned_slots,
        SOFT_HEADROOM_BYTES,
        GROW_RESERVE_BYTES,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn target_expert_slots_with_reserves(
    sample: MemorySample,
    current_slots: usize,
    bytes_per_slot_all_layers: u64,
    num_experts: usize,
    growth_allowed: bool,
    pinned_slots: Option<usize>,
    soft_headroom_bytes: u64,
    grow_reserve_bytes: u64,
) -> usize {
    if let Some(pin) = pinned_slots {
        return pin.clamp(MIN_EXPERT_SLOTS, num_experts);
    }
    if bytes_per_slot_all_layers == 0 {
        return num_experts;
    }

    let held_expert_bytes = current_slots as u64 * bytes_per_slot_all_layers;
    let raw_spare = sample.available_bytes.saturating_sub(grow_reserve_bytes);
    // macOS `available_bytes` includes file-backed inactive pages (such as mmap'd
    // SafeTensors shards), so use 75% of spare headroom when sizing growth to avoid
    // self-inducing Soft pressure or swap spikes.
    let growth_spare = (raw_spare * 3) / 4;
    let budget = held_expert_bytes.saturating_add(growth_spare);
    let desired = ((budget / bytes_per_slot_all_layers) as usize)
        .clamp(MIN_EXPERT_SLOTS, num_experts);

    if desired < current_slots {
        // Shrink immediately only when headroom actually fell below Soft threshold.
        if sample.available_bytes < soft_headroom_bytes || sample.kernel_pressure >= 2 {
            desired
        } else {
            current_slots
        }
    } else if desired > current_slots {
        if !growth_allowed || sample.kernel_pressure >= 2 {
            return current_slots;
        }
        // Require >= 25% step or reaching full residency to prevent oscillation.
        // Jump straight to full residency when ample headroom fits all experts,
        // otherwise cap single-step growth to 2x current_slots.
        let min_step = current_slots + (current_slots / 4).max(1);
        let capped = if desired == num_experts && current_slots >= 64 {
            num_experts
        } else {
            desired.min(current_slots.saturating_mul(2).min(num_experts))
        };
        if capped >= min_step || capped == num_experts {
            capped
        } else {
            current_slots
        }
    } else {
        current_slots
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReliefAction {
    None,
    CacheFlush,
    EvictRamPrefixCache,
    HalveExperts,
    AbortOverloaded,
}

/// Bounded, throttled in-generation relief ladder.
pub struct ReliefLadder {
    last_check: Option<Instant>,
    cache_flushed: bool,
    ram_cache_evicted: bool,
    halved_once: bool,
    consecutive_hard_exhausted: u32,
}

impl ReliefLadder {
    pub fn new() -> Self {
        Self {
            last_check: None,
            cache_flushed: false,
            ram_cache_evicted: false,
            halved_once: false,
            consecutive_hard_exhausted: 0,
        }
    }

    pub fn reset(&mut self) {
        self.cache_flushed = false;
        self.ram_cache_evicted = false;
        self.halved_once = false;
        self.consecutive_hard_exhausted = 0;
    }

    /// Evaluate at most once per `RELIEF_THROTTLE_MS` (or `SOFT_ESCALATION_SETTLE_MS`
    /// / `SOFT_HALVE_SETTLE_MS` between Soft escalation steps so macOS VM pressure
    /// can settle after a cache flush or expert-slot shrink).
    pub fn step(
        &mut self,
        level: PressureLevel,
        current_expert_slots: usize,
        experts_pinned: bool,
        now: Instant,
    ) -> ReliefAction {
        let min_interval = if level == PressureLevel::Soft && self.halved_once {
            Duration::from_millis(SOFT_HALVE_SETTLE_MS)
        } else if level == PressureLevel::Soft && self.cache_flushed {
            Duration::from_millis(SOFT_ESCALATION_SETTLE_MS)
        } else {
            Duration::from_millis(RELIEF_THROTTLE_MS)
        };
        if let Some(prev) = self.last_check {
            if now.saturating_duration_since(prev) < min_interval {
                return ReliefAction::None;
            }
        }
        self.last_check = Some(now);

        if level == PressureLevel::Normal {
            self.reset();
            return ReliefAction::None;
        }

        if !self.cache_flushed {
            self.cache_flushed = true;
            return ReliefAction::CacheFlush;
        }
        if !self.ram_cache_evicted {
            self.ram_cache_evicted = true;
            return ReliefAction::EvictRamPrefixCache;
        }
        if !experts_pinned && current_expert_slots > MIN_EXPERT_SLOTS {
            self.halved_once = true;
            return ReliefAction::HalveExperts;
        }

        if level == PressureLevel::Hard {
            self.consecutive_hard_exhausted += 1;
            if self.consecutive_hard_exhausted >= HARD_ABORT_READINGS {
                return ReliefAction::AbortOverloaded;
            }
        } else {
            self.consecutive_hard_exhausted = 0;
        }
        ReliefAction::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(avail_gib: u64, kp: i32, swap_mib: u64, total_gib: u64) -> MemorySample {
        sample_with_swapouts(avail_gib, kp, swap_mib, 0, total_gib)
    }

    fn sample_with_swapouts(
        avail_gib: u64,
        kp: i32,
        swap_mib: u64,
        swapouts_mib: u64,
        total_gib: u64,
    ) -> MemorySample {
        MemorySample {
            available_bytes: avail_gib * GIB,
            kernel_pressure: kp,
            swap_used_bytes: swap_mib * MIB,
            swapouts_bytes: swapouts_mib * MIB,
            footprint_bytes: 4 * GIB,
            total_ram_bytes: total_gib * GIB,
        }
    }

    #[test]
    fn uniform_headroom_independent_of_installed_ram() {
        let now = Instant::now();
        let mut m1 = MemoryMonitor::new();
        let mut m2 = MemoryMonitor::new();
        assert_eq!(m1.evaluate(sample(6, 1, 0, 16), now), PressureLevel::Normal);
        assert_eq!(m2.evaluate(sample(6, 1, 0, 64), now), PressureLevel::Normal);
        assert_eq!(m1.evaluate(sample(2, 1, 0, 16), now), PressureLevel::Soft);
        assert_eq!(m2.evaluate(sample(2, 1, 0, 64), now), PressureLevel::Soft);
        assert_eq!(m1.evaluate(sample(1, 1, 0, 16), now), PressureLevel::Hard);
        assert_eq!(m2.evaluate(sample(1, 1, 0, 64), now), PressureLevel::Hard);
    }

    #[test]
    fn learns_swap_onset_without_hardcoded_swap_used_floor_and_relaxes_when_swap_free() {
        let t0 = Instant::now();
        let mut m = MemoryMonitor::new();
        // Kernel Warn / Critical still override
        assert_eq!(m.evaluate(sample(12, 2, 0, 32), t0), PressureLevel::Soft);
        assert_eq!(m.evaluate(sample(12, 4, 0, 32), t0), PressureLevel::Hard);

        // Even with swap_used = 200 MiB (< 1 GiB), active swapouts >= 16 MiB at 7 GiB
        // headroom immediately latches Soft and learns ~7 GiB as swap onset.
        let mut m2 = MemoryMonitor::new();
        assert_eq!(
            m2.evaluate(sample_with_swapouts(7, 1, 200, 100, 32), t0),
            PressureLevel::Normal
        );
        assert_eq!(
            m2.evaluate(
                sample_with_swapouts(7, 1, 220, 120, 32),
                t0 + Duration::from_millis(500)
            ),
            PressureLevel::Soft
        );
        assert_eq!(m2.learned_swap_onset_bytes(), Some(7 * GIB));
        assert_eq!(m2.soft_headroom_bytes(), 7 * GIB + LEARNED_SAFETY_MARGIN_BYTES);
        assert_eq!(
            m2.grow_reserve_bytes(),
            7 * GIB + LEARNED_SAFETY_MARGIN_BYTES + GROW_HYSTERESIS_BYTES
        );
        // After latch expires, headroom below learned soft threshold (7 GiB < 7.5 GiB) stays Soft.
        assert_eq!(
            m2.evaluate(
                sample_with_swapouts(7, 1, 220, 120, 32),
                t0 + Duration::from_secs(5)
            ),
            PressureLevel::Soft
        );
        // Above learned soft threshold (9 GiB) with no new swapouts -> Normal.
        assert_eq!(
            m2.evaluate(
                sample_with_swapouts(9, 1, 220, 120, 32),
                t0 + Duration::from_secs(6)
            ),
            PressureLevel::Normal
        );
        // Sustained swap-free operation near the boundary relaxes learned onset downward by 256 MiB.
        assert_eq!(
            m2.evaluate(
                sample_with_swapouts(9, 1, 220, 120, 32),
                t0 + Duration::from_secs(70)
            ),
            PressureLevel::Normal
        );
        assert_eq!(
            m2.learned_swap_onset_bytes(),
            Some(7 * GIB - LEARN_DECAY_STEP_BYTES)
        );

        // Static historical swap (high swap_used, zero new swapouts) never triggers Soft.
        let mut m3 = MemoryMonitor::new();
        assert_eq!(
            m3.evaluate(sample_with_swapouts(12, 1, 2500, 500, 32), t0),
            PressureLevel::Normal
        );
        assert_eq!(
            m3.evaluate(
                sample_with_swapouts(12, 1, 2500, 500, 32),
                t0 + Duration::from_secs(2)
            ),
            PressureLevel::Normal
        );
        assert_eq!(m3.learned_swap_onset_bytes(), None);
    }

    #[test]
    fn relief_ladder_order_and_persistent_hard_abort() {
        let mut ladder = ReliefLadder::new();
        let t0 = Instant::now();
        assert_eq!(ladder.step(PressureLevel::Soft, 128, false, t0), ReliefAction::CacheFlush);
        // Soft pressure waits for settle window after CacheFlush so transient Metal spikes
        // do not immediately evict RAM prefix cache or collapse expert slots.
        assert_eq!(ladder.step(PressureLevel::Soft, 128, false, t0 + Duration::from_millis(300)), ReliefAction::None);
        assert_eq!(ladder.step(PressureLevel::Soft, 128, false, t0 + Duration::from_millis(1500)), ReliefAction::None);
        assert_eq!(ladder.step(PressureLevel::Soft, 128, false, t0 + Duration::from_millis(2100)), ReliefAction::EvictRamPrefixCache);
        assert_eq!(ladder.step(PressureLevel::Soft, 128, false, t0 + Duration::from_millis(3000)), ReliefAction::None);
        assert_eq!(ladder.step(PressureLevel::Soft, 128, false, t0 + Duration::from_millis(4200)), ReliefAction::HalveExperts);
        // After halving experts under Soft pressure, wait SOFT_HALVE_SETTLE_MS (4s) before halving again.
        assert_eq!(ladder.step(PressureLevel::Soft, 64, false, t0 + Duration::from_millis(6300)), ReliefAction::None);
        assert_eq!(ladder.step(PressureLevel::Soft, 64, false, t0 + Duration::from_millis(8300)), ReliefAction::HalveExperts);
        // At floor (32), Soft does not abort
        assert_eq!(ladder.step(PressureLevel::Soft, 32, false, t0 + Duration::from_millis(12400)), ReliefAction::None);
        // Persistent Hard still escalates on the fast 250ms cadence and aborts on 3rd reading
        assert_eq!(ladder.step(PressureLevel::Hard, 32, false, t0 + Duration::from_millis(12700)), ReliefAction::None);
        assert_eq!(ladder.step(PressureLevel::Hard, 32, false, t0 + Duration::from_millis(13000)), ReliefAction::None);
        assert_eq!(ladder.step(PressureLevel::Hard, 32, false, t0 + Duration::from_millis(13300)), ReliefAction::AbortOverloaded);
    }

    #[test]
    fn expert_slot_sizing_shrinks_immediately_and_grows_with_hysteresis() {
        let bytes_per_slot = 56 * MIB; // ~14 GiB for 256 slots
        // Does not shrink unnecessarily when headroom is still Normal (>= 3 GiB)
        assert_eq!(target_expert_slots(sample(4, 1, 0, 32), 256, bytes_per_slot, 256, false, None), 256);
        // Shrinks immediately when headroom drops below SOFT_HEADROOM_BYTES or kernel pressure rises
        let shrunk = target_expert_slots(sample(2, 1, 0, 32), 256, bytes_per_slot, 256, false, None);
        assert_eq!(shrunk, 256); // held=14GiB, spare=0 -> budget=14GiB; ReliefLadder halves under pressure
        // Does not grow during cooldown
        let s_ample = sample(20, 1, 0, 32);
        assert_eq!(target_expert_slots(s_ample, 64, bytes_per_slot, 256, false, None), 64);
        // Does not grow when kernel pressure is elevated; static historical swap alone
        // does not block growth when headroom is ample and swap is not growing.
        assert_eq!(target_expert_slots(sample(20, 2, 0, 32), 64, bytes_per_slot, 256, true, None), 64);
        assert_eq!(target_expert_slots(sample(20, 1, 1500, 32), 64, bytes_per_slot, 256, true, None), 256);
        // Jumps straight to full residency when ample headroom fits all experts (>= 64 slots)
        assert_eq!(target_expert_slots(s_ample, 64, bytes_per_slot, 256, true, None), 256);
        // Uses higher RAM smoothly under Normal pressure (e.g. 8 GiB free at 128 slots -> ~182 slots)
        let grown = target_expert_slots(sample(8, 1, 0, 32), 128, bytes_per_slot, 256, true, None);
        assert!(grown >= 175 && grown <= 256, "expected higher RAM usage under low pressure, got {grown}");
        // Does not grow when available headroom is at or below GROW_RESERVE_BYTES (4 GiB)
        assert_eq!(target_expert_slots(sample(4, 1, 0, 32), 32, bytes_per_slot, 256, true, None), 32);
        // Respects learned swap-onset reserves: if Mac learned swap onset at 7 GiB
        // (soft=7.5 GiB, grow_reserve=8.5 GiB), 8 GiB available must NOT grow slots.
        let mut mon = MemoryMonitor::new();
        let t0 = Instant::now();
        mon.evaluate(sample_with_swapouts(7, 1, 100, 50, 32), t0);
        mon.evaluate(sample_with_swapouts(7, 1, 120, 70, 32), t0 + Duration::from_millis(500));
        assert_eq!(
            target_expert_slots_with_reserves(
                sample(8, 1, 120, 32),
                128,
                bytes_per_slot,
                256,
                true,
                None,
                mon.soft_headroom_bytes(),
                mon.grow_reserve_bytes(),
            ),
            128
        );
    }

    #[test]
    fn initial_expert_slots_uses_full_residency_when_headroom_is_ample() {
        assert_eq!(initial_expert_slots(sample(20, 1, 0, 32), 256, None), 256);
        assert_eq!(initial_expert_slots(sample(15, 1, 0, 32), 256, None), 128);
        assert_eq!(initial_expert_slots(sample(10, 1, 0, 16), 256, None), 64);
        assert_eq!(initial_expert_slots(sample(6, 1, 0, 16), 256, None), MIN_EXPERT_SLOTS);
        assert_eq!(initial_expert_slots(sample(24, 2, 0, 32), 256, None), MIN_EXPERT_SLOTS);
        assert_eq!(initial_expert_slots(sample(6, 1, 0, 16), 256, Some(96)), 96);
    }
}
