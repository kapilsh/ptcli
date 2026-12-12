//! Turning a 50-frame stack into the one line you wanted.
//!
//! A snapshot frame is {name, filename, line}. An allocation carries the whole
//! unwound stack, and most of it is the allocator, the dispatcher, autograd's
//! generated code and CPython's eval loop. Frames are sorted into your code, an
//! installed package, and the runtime, and the innermost one you can change is
//! blamed. A port of memory viz's `src/lib/frames.js`.

use std::sync::LazyLock;

use regex::Regex;

use crate::mem::value::js_num;

/// One frame, as the snapshot wrote it. Fields it did not write are None.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub filename: Option<String>,
    pub line: Option<f64>,
    pub name: Option<String>,
    pub fx_node_name: Option<String>,
    pub fx_node_op: Option<String>,
    pub fx_node_target: Option<String>,
    pub fx_original_trace: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Your code.
    User,
    /// Installed Python packages, torch included.
    Library,
    /// C/C++: the allocator, ATen, autograd, CPython.
    Runtime,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::User => "user",
            Kind::Library => "library",
            Kind::Runtime => "runtime",
        }
    }
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}
re!(PY, r"(?i)\.py$");
re!(SITE_PACKAGES, r"[/\\](site|dist)-packages[/\\]");
re!(TORCH_PKG, r"[/\\]torch[/\\]");
re!(CPYTHON_SRC, r"[/\\](Python|Objects|Modules|Include)[/\\][^/\\]+\.(c|h)$");
// Code torch.compile generated (inductor's cache, /tmp/torchinductor_<user>/).
re!(GENERATED, r"[/\\]torchinductor_[^/\\]*[/\\]");
re!(BACKWARD_NODE, r"autograd::generated::(\w+)::apply\b");
re!(ATEN_OP, r"\bat::_ops::(\w+)::(?:call|redispatch)\b");
re!(UNWINDER, r"unwind::unwind|CapturedTraceback::gather|gather_with_cpp");
re!(SEP, r"[/\\]");

pub fn kind(f: &Frame) -> Kind {
    let file = f.filename.as_deref().unwrap_or("");
    if !PY.is_match(file) {
        return Kind::Runtime;
    }
    if SITE_PACKAGES.is_match(file) || TORCH_PKG.is_match(file) || GENERATED.is_match(file) {
        return Kind::Library;
    }
    if CPYTHON_SRC.is_match(file) {
        return Kind::Runtime;
    }
    Kind::User
}

pub fn is_python(f: &Frame) -> bool {
    kind(f) != Kind::Runtime
}

/// The frame to put on the row: the innermost one in your own code, else the
/// innermost library frame, else, for a stack with no Python at all (an
/// allocation in backward, on autograd's thread), the autograd node or the
/// aten op, else any frame that names a file and is not the unwinder.
pub fn blame<'a>(frames: &[&'a Frame]) -> Option<&'a Frame> {
    blame_pos(frames).map(|p| frames[p])
}

/// Where in the stack the blamed frame is.
pub fn blame_pos(frames: &[&Frame]) -> Option<usize> {
    if frames.is_empty() {
        return None;
    }
    fn name(f: &Frame) -> &str {
        f.name.as_deref().unwrap_or("")
    }
    let named = |f: &Frame| f.filename.as_deref().is_some_and(|x| x != "??" && !x.is_empty());
    let find = |t: &dyn Fn(&Frame) -> bool| frames.iter().position(|f| t(f));
    find(&|f| kind(f) == Kind::User)
        .or_else(|| find(&|f| kind(f) == Kind::Library))
        .or_else(|| find(&|f| BACKWARD_NODE.is_match(name(f))))
        .or_else(|| find(&|f| ATEN_OP.is_match(name(f))))
        .or_else(|| find(&|f| named(f) && !UNWINDER.is_match(name(f))))
        .or_else(|| find(&|f| !UNWINDER.is_match(name(f))))
        .or(Some(0))
}

/// How JavaScript writes a field in a template string: undefined if missing.
fn js_field(s: &Option<String>) -> String {
    s.clone().unwrap_or_else(|| "undefined".into())
}

/// Stable identity for grouping allocations that came from the same line.
pub fn key(f: Option<&Frame>) -> String {
    match f {
        None => "<no stack>".into(),
        Some(f) => format!("{}:{}:{}", js_field(&f.filename), f.line.map_or_else(|| "undefined".into(), js_num), js_field(&f.name)),
    }
}

/// `train.py:17  <module>`: the long path is noise in a table.
pub fn label(f: Option<&Frame>) -> String {
    let Some(f) = f else { return "<no stack>".into() };
    let name = f.name.clone().unwrap_or_default();
    if kind(f) == Kind::Runtime {
        if let Some(c) = BACKWARD_NODE.captures(&name) {
            return format!("{}  (autograd backward)", &c[1]);
        }
        if let Some(c) = ATEN_OP.captures(&name) {
            return format!("aten::{}", &c[1]);
        }
    }
    let file = f.filename.clone().unwrap_or_else(|| "??".into());
    let base = SEP.split(&file).last().filter(|s| !s.is_empty()).unwrap_or(&file).to_owned();
    let where_ = match f.line {
        Some(l) if l != 0.0 && !l.is_nan() => format!("{base}:{}", js_num(l)),
        _ => base,
    };
    if name.is_empty() { where_ } else { format!("{where_}  {name}") }
}

/// The readable part of a stack: Python frames if there are any, else all of it,
/// because showing nothing is worse than showing C++.
pub fn display<'a>(frames: &[&'a Frame]) -> Vec<&'a Frame> {
    let py: Vec<&Frame> = frames.iter().copied().filter(|f| is_python(f)).collect();
    if py.is_empty() { frames.to_vec() } else { py }
}

/// The innermost frame torch.compile mapped to an FX node, if any.
pub fn fx_frame<'a>(frames: &[&'a Frame]) -> Option<&'a Frame> {
    let set = |s: &Option<String>| s.as_deref().is_some_and(|x| !x.is_empty());
    frames.iter().copied().find(|f| set(&f.fx_node_name) || set(&f.fx_node_op) || set(&f.fx_node_target))
}

/// `node mm_1 · call_function · aten.mm.default`, or ''.
pub fn fx_label(f: Option<&Frame>) -> String {
    let Some(f) = f else { return String::new() };
    let mut parts = vec![];
    if let Some(x) = f.fx_node_name.as_deref().filter(|x| !x.is_empty()) {
        parts.push(format!("node {x}"));
    }
    for x in [&f.fx_node_op, &f.fx_node_target] {
        if let Some(x) = x.as_deref().filter(|x| !x.is_empty()) {
            parts.push(x.to_owned());
        }
    }
    parts.join(" · ")
}

/// A frame as one line of a stack: `path:line  name`.
pub fn line(f: &Frame) -> String {
    let file = f.filename.as_deref().filter(|x| *x != "??" && !x.is_empty());
    let name = f.name.as_deref().unwrap_or("");
    match file {
        Some(file) => format!("{file}:{}  {name}", f.line.map_or_else(|| "undefined".into(), js_num)),
        None => format!("·  {name}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fr(file: &str, line: f64, name: &str) -> Frame {
        Frame { filename: Some(file.into()), line: Some(line), name: Some(name.into()), ..Default::default() }
    }
    #[test]
    fn generated_code_is_not_blamed() {
        let mut g = fr("/tmp/torchinductor_me/ab/cabc.py", 90.0, "call");
        g.fx_node_op = Some("call_function".into());
        g.fx_node_name = Some("mm_1".into());
        g.fx_node_target = Some("aten.mm.default".into());
        let u = fr("/app/train.py", 40.0, "step");
        assert_eq!(label(blame(&[&g, &u])), "train.py:40  step");
        assert_eq!(fx_label(fx_frame(&[&u, &g, &u])), "node mm_1 · call_function · aten.mm.default");
        assert_eq!(fx_label(Some(&u)), "");
    }
    #[test]
    fn a_backward_allocation_is_blamed_on_its_autograd_node() {
        let cpp =
            |name: &str, file: &str| Frame { filename: Some(file.into()), line: Some(0.0), name: Some(name.into()), ..Default::default() };
        let frames = [
            cpp("torch::unwind::unwind()", "??"),
            cpp("torch::cuda::(anonymous namespace)::gather_with_cpp()", "memory_snapshot.cpp"),
            cpp("c10::cuda::CUDACachingAllocator::Native::NativeCachingAllocator::malloc(void**)", "??"),
            cpp("at::_ops::mm::call(at::Tensor const&, at::Tensor const&)", "??"),
            cpp("torch::autograd::generated::AddmmBackward0::apply(std::vector<at::Tensor>&&)", "??"),
            cpp("torch::autograd::Engine::thread_main()", "??"),
        ];
        let r: Vec<&Frame> = frames.iter().collect();
        assert_eq!(label(blame(&r)), "AddmmBackward0  (autograd backward)");
        assert_eq!(label(blame(&r[..4])), "aten::mm");
        assert!(blame(&r[..3]).unwrap().name.as_ref().unwrap().contains("malloc"));
    }
    #[test]
    fn kinds() {
        assert_eq!(kind(&fr("/usr/lib/python3.12/site-packages/torch/nn/modules/module.py", 1.0, "x")), Kind::Library);
        assert_eq!(kind(&fr("/app/train.py", 1.0, "x")), Kind::User);
        assert_eq!(kind(&fr("??", 0.0, "malloc")), Kind::Runtime);
        assert_eq!(kind(&fr("/build/cpython/Objects/call.py", 1.0, "x")), Kind::User);
    }
}
