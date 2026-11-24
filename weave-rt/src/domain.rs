#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhysicalDomain {
    Photonic,
    Electronic,
    Magnetic,
    Quantum,
    Thermal,
}

#[derive(Debug, Clone)]
pub struct DomainSlot {
    pub domain_type: PhysicalDomain,
    pub pcu_range: std::ops::Range<u32>,
    pub time_slice_us: f64,
    pub active: bool,
}

#[derive(Debug, Clone)]
pub struct Fsm5dScheduler {
    pub slots: [DomainSlot; 5],
    pub current_slot: usize,
    pub step: u64,
}

impl Fsm5dScheduler {
    pub fn new(pcu_count: u32) -> Self {
        let per_domain = pcu_count / 5;
        let slots = [
            DomainSlot {
                domain_type: PhysicalDomain::Photonic,
                pcu_range: 0..per_domain,
                time_slice_us: 10.0,
                active: true,
            },
            DomainSlot {
                domain_type: PhysicalDomain::Electronic,
                pcu_range: per_domain..per_domain * 2,
                time_slice_us: 10.0,
                active: true,
            },
            DomainSlot {
                domain_type: PhysicalDomain::Magnetic,
                pcu_range: per_domain * 2..per_domain * 3,
                time_slice_us: 10.0,
                active: true,
            },
            DomainSlot {
                domain_type: PhysicalDomain::Quantum,
                pcu_range: per_domain * 3..per_domain * 4,
                time_slice_us: 10.0,
                active: true,
            },
            DomainSlot {
                domain_type: PhysicalDomain::Thermal,
                pcu_range: per_domain * 4..pcu_count,
                time_slice_us: 10.0,
                active: true,
            },
        ];
        Self {
            slots,
            current_slot: 0,
            step: 0,
        }
    }

    pub fn tick(&mut self) -> PhysicalDomain {
        self.step += 1;
        self.current_slot = (self.current_slot + 1) % 5;
        self.slots[self.current_slot].domain_type
    }

    pub fn get_current_domain(&self) -> PhysicalDomain {
        self.slots[self.current_slot].domain_type
    }

    pub fn switch_to(&mut self, domain: PhysicalDomain) {
        if let Some(idx) = self.slots.iter().position(|s| s.domain_type == domain) {
            self.current_slot = idx;
        }
    }

    pub fn allocate_pcus(&mut self, domain: PhysicalDomain, count: u32) -> std::ops::Range<u32> {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.domain_type == domain) {
            let start = slot.pcu_range.start;
            let end = (start + count).min(slot.pcu_range.end);
            slot.pcu_range = end..slot.pcu_range.end;
            start..end
        } else {
            0..0
        }
    }
}
