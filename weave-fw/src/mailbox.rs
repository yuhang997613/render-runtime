
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MbxType {
    SubmitCmdbuf = 0,
    QueryStatus = 1,
    SetPowerState = 2,
    GetTemp = 3,
    SetFwLog = 4,
    PsoHotload = 5,
    BindResource = 6,
    FramePresent = 7,
    NocRouteCfg = 8,
    PcuAlloc = 9,
}

#[derive(Debug, Clone, Copy)]
pub struct MailboxMessage {
    pub msg_type: MbxType,
    pub seq: u32,
    pub payload: [u32; 14],
    pub timestamp_ns: u64,
}

#[derive(Debug, Clone)]
pub struct Mailbox {
    pub h2f: VecDeque<MailboxMessage>,
    pub f2h: VecDeque<MailboxMessage>,
    pub seq: u32,
    pub processed: u64,
    time_ns: u64,
}

impl Mailbox {
    pub fn new() -> Self {
        Self {
            h2f: VecDeque::new(),
            f2h: VecDeque::new(),
            seq: 0,
            processed: 0,
            time_ns: 0,
        }
    }

    pub fn host_send(&mut self, msg_type: MbxType, payload: [u32; 14]) {
        self.time_ns += 250;
        let msg = MailboxMessage {
            msg_type,
            seq: self.seq,
            payload,
            timestamp_ns: self.time_ns,
        };
        self.seq += 1;
        self.h2f.push_back(msg);
    }

    pub fn fw_receive(&mut self) -> Option<MailboxMessage> {
        if let Some(msg) = self.h2f.pop_front() {
            self.processed += 1;
            Some(msg)
        } else {
            None
        }
    }

    pub fn fw_send(&mut self, msg_type: MbxType, payload: [u32; 14]) {
        self.time_ns += 250;
        let msg = MailboxMessage {
            msg_type,
            seq: self.seq,
            payload,
            timestamp_ns: self.time_ns,
        };
        self.seq += 1;
        self.f2h.push_back(msg);
    }

    pub fn host_receive(&mut self) -> Option<MailboxMessage> {
        self.f2h.pop_front()
    }

    pub fn get_pending_count(&self) -> (usize, usize) {
        (self.h2f.len(), self.f2h.len())
    }
}

impl Default for Mailbox {
    fn default() -> Self {
        Self::new()
    }
}
