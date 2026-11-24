#[derive(Debug, Clone)]
pub struct RenderBundleEncoder;

#[derive(Debug, Clone)]
pub struct RenderBundleDesc<'a> {
    pub label: Option<&'a str>,
}

#[derive(Debug, Clone)]
pub struct RenderBundle;

impl RenderBundleEncoder {
    pub fn new() -> Self {
        RenderBundleEncoder
    }

    pub fn finish(self, _desc: &RenderBundleDesc) -> RenderBundle {
        RenderBundle
    }
}

impl Default for RenderBundleEncoder {
    fn default() -> Self {
        Self::new()
    }
}
