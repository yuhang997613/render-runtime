use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceState {
    Common,
    VertexConstantBuffer,
    IndexBuffer,
    RenderTarget,
    UnorderedAccess,
    DepthWrite,
    DepthRead,
    PixelShaderResource,
    NonPixelShaderResource,
    StreamOut,
    CopyDest,
    CopySource,
    Present,
    GenericRead,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StateBarrier {
    pub resource: u64,
    pub state_before: ResourceState,
    pub state_after: ResourceState,
}

#[derive(Debug, Default)]
pub struct StateTracker {
    pub resource_states: HashMap<u64, ResourceState>,
    pub pending_barriers: Vec<StateBarrier>,
}

impl StateTracker {
    pub fn new() -> Self {
        Self {
            resource_states: HashMap::new(),
            pending_barriers: Vec::new(),
        }
    }

    pub fn transition(&mut self, resource: u64, new_state: ResourceState) {
        let current = self.resource_states.get(&resource).copied().unwrap_or(ResourceState::Common);
        if current != new_state {
            self.pending_barriers.push(StateBarrier {
                resource,
                state_before: current,
                state_after: new_state,
            });
            self.resource_states.insert(resource, new_state);
        }
    }

    pub fn flush_barriers(&mut self) -> Vec<StateBarrier> {
        let barriers = std::mem::take(&mut self.pending_barriers);
        barriers
    }

    pub fn get_state(&self, resource: u64) -> ResourceState {
        self.resource_states.get(&resource).copied().unwrap_or(ResourceState::Common)
    }

    pub fn has_pending_barriers(&self) -> bool {
        !self.pending_barriers.is_empty()
    }
}
