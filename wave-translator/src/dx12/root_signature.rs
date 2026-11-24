use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DescriptorRangeType {
    Cbv,
    Srv,
    Uav,
    Sampler,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorRange {
    pub range_type: DescriptorRangeType,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum RootParameter {
    DescriptorTable(Vec<DescriptorRange>),
    Constants(u32, u32),
    Cbv(u32),
    Srv(u32),
    Uav(u32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSamplerDesc {
    pub shader_register: u32,
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindingType {
    UniformBuffer,
    SampledImage,
    StorageImage,
    Sampler,
    Constant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QslBinding {
    pub binding_point: u32,
    pub descriptor_set: u32,
    pub binding_type: BindingType,
}

#[derive(Debug, Clone)]
pub struct WaveRootSignature {
    pub parameters: Vec<RootParameter>,
    pub static_samplers: Vec<StaticSamplerDesc>,
    pub hash: u64,
}

impl WaveRootSignature {
    pub fn new(parameters: Vec<RootParameter>, static_samplers: Vec<StaticSamplerDesc>) -> Self {
        let mut hasher = DefaultHasher::new();
        parameters.hash(&mut hasher);
        let hash = hasher.finish();
        Self {
            parameters,
            static_samplers,
            hash,
        }
    }

    pub fn hash(&self) -> u64 {
        self.hash
    }

    pub fn translate_to_binding_model(&self) -> Vec<QslBinding> {
        let mut bindings = Vec::new();
        let mut set = 0u32;
        let mut binding = 0u32;
        for param in &self.parameters {
            match param {
                RootParameter::DescriptorTable(ranges) => {
                    for range in ranges {
                        for _ in 0..range.num_descriptors {
                            let bt = match range.range_type {
                                DescriptorRangeType::Cbv => BindingType::UniformBuffer,
                                DescriptorRangeType::Srv => BindingType::SampledImage,
                                DescriptorRangeType::Uav => BindingType::StorageImage,
                                DescriptorRangeType::Sampler => BindingType::Sampler,
                            };
                            bindings.push(QslBinding {
                                binding_point: binding,
                                descriptor_set: set,
                                binding_type: bt,
                            });
                            binding += 1;
                        }
                    }
                    set += 1;
                    binding = 0;
                }
                RootParameter::Constants(_, _) => {
                    bindings.push(QslBinding {
                        binding_point: binding,
                        descriptor_set: set,
                        binding_type: BindingType::Constant,
                    });
                    binding += 1;
                }
                RootParameter::Cbv(_) => {
                    bindings.push(QslBinding {
                        binding_point: binding,
                        descriptor_set: set,
                        binding_type: BindingType::UniformBuffer,
                    });
                    binding += 1;
                }
                RootParameter::Srv(_) => {
                    bindings.push(QslBinding {
                        binding_point: binding,
                        descriptor_set: set,
                        binding_type: BindingType::SampledImage,
                    });
                    binding += 1;
                }
                RootParameter::Uav(_) => {
                    bindings.push(QslBinding {
                        binding_point: binding,
                        descriptor_set: set,
                        binding_type: BindingType::StorageImage,
                    });
                    binding += 1;
                }
            }
        }
        bindings
    }
}
