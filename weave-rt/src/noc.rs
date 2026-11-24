use crate::pcu::TaskDomain;

#[derive(Debug, Clone)]
pub struct NocPacket {
    pub src_pcu: u32,
    pub dst_pcu: u32,
    pub payload_bytes: u32,
    pub domain: TaskDomain,
    pub priority: u8,
}

#[derive(Debug, Clone)]
pub struct NocRouter {
    pub grid_width: u32,
    pub grid_height: u32,
    pub bisection_bw_tbs: f64,
}

impl NocRouter {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            grid_width: width,
            grid_height: height,
            bisection_bw_tbs: 8.0,
        }
    }

    pub fn manhattan_distance(&self, src: u32, dst: u32) -> u32 {
        let sx = src % self.grid_width;
        let sy = src / self.grid_width;
        let dx = dst % self.grid_width;
        let dy = dst / self.grid_width;
        (sx as i32 - dx as i32).unsigned_abs() + (sy as i32 - dy as i32).unsigned_abs()
    }
}

#[derive(Debug)]
pub struct NocScheduler {
    router: NocRouter,
    packet_queue: Vec<NocPacket>,
    delivered_count: u64,
    current_cycle: u64,
}

impl NocScheduler {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            router: NocRouter::new(width, height),
            packet_queue: Vec::new(),
            delivered_count: 0,
            current_cycle: 0,
        }
    }

    pub fn submit_packet(&mut self, packet: NocPacket) {
        self.packet_queue.push(packet);
    }

    pub fn tick(&mut self) -> usize {
        self.current_cycle += 1;
        let to_deliver = std::cmp::min(16, self.packet_queue.len());
        let delivered = self.packet_queue.drain(0..to_deliver).count();
        self.delivered_count += delivered as u64;
        delivered
    }

    pub fn get_latency_ns(&self, packet: &NocPacket) -> f64 {
        let hops = self.router.manhattan_distance(packet.src_pcu, packet.dst_pcu);
        hops as f64 * 2.0
    }

    pub fn pending_packets(&self) -> usize {
        self.packet_queue.len()
    }
}

impl Clone for NocScheduler {
    fn clone(&self) -> Self {
        Self {
            router: self.router.clone(),
            packet_queue: self.packet_queue.clone(),
            delivered_count: self.delivered_count,
            current_cycle: self.current_cycle,
        }
    }
}
