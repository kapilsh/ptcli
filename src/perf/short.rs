//! Names short enough to read. A GPU kernel's name is its whole C++ signature,
//! and the first hundred characters of most are the same. What tells them apart
//! is the functor buried in the template arguments, so that goes first:
//!
//! ```text
//! void at::native::vectorized_elementwise_kernel<4, at::native::GeluCUDAKernelImpl(...
//!   -> Gelu · vectorized_elementwise_kernel
//! ```
//!
//! (The same as perfview's shortName.js.)

use std::sync::LazyLock;

use regex::Regex;

// Templates that say how a kernel loops, not what it computes.
static GENERIC: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(vectorized_elementwise_kernel|elementwise_kernel|elementwise_kernel_with_index|multi_tensor_apply_kernel|reduce_kernel|Kernel2?|global_kernel)$").unwrap()
});
static SHAPES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(Unary|Binary|Ternary|Pointwise)(Op)?(Scalar|Tensor|List)*$").unwrap());
static GEMM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"cutlass_\w*?([sdhcz]?gemm\w*)").unwrap());
// The JavaScript has a lookahead for the character after a functor's name; it is
// never a word character, so taking it into the match changes nothing.
static FUNCTOR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(\w+?)(?:CUDAKernelImpl|KernelImpl|_kernel_cuda|_kernel_impl|Functor|_functor)(?:_(\w+))?[<(,>: ]|std::(multiplies|divides|plus|minus)\b|::(Sqrt|Exp|Abs|Neg|Reciprocal)<").unwrap()
});
static BUILTIN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^<built-in (?:function|method) (\w+)").unwrap());
static PY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(.*?)([^/\\]+\.py)\((\d+)\): (.*)$").unwrap());
static CPP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\w>]\(.*\)$").unwrap());
static FUNC_WRAPPER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(gpu|func_wrapper)").unwrap());

fn functor(args: &str) -> Option<String> {
    if let Some(c) = GEMM.captures(args) {
        return Some(c[1].to_owned());
    }
    for c in FUNCTOR.captures_iter(args) {
        let s = if let Some(op) = c.get(3) {
            op.as_str()
        } else if let Some(f) = c.get(4) {
            f.as_str()
        } else {
            let a = c.get(1).map_or("", |m| m.as_str());
            match c.get(2) {
                Some(b) if a == "CUDA" => b.as_str(),
                _ => a,
            }
        };
        if !SHAPES.is_match(s) && !FUNC_WRAPPER.is_match(s) {
            return Some(s.to_owned());
        }
    }
    None
}

/// The function's own name: what comes before its parameter list, less any
/// return type. Both can be full of template arguments, so brackets are counted.
fn kernel_name(s: &str) -> String {
    let flat = s.replace("(anonymous namespace)::", "");
    let b = flat.as_bytes();
    let (mut depth, mut word, mut cut, mut open) = (0i32, 0usize, -1isize, 0usize);
    let mut args = "";
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'<' => {
                if depth == 0 {
                    open = i
                }
                depth += 1;
            }
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    args = &flat[open..=i];
                    cut = open as isize;
                }
            }
            b'(' if depth == 0 => {
                if cut < word as isize {
                    cut = i as isize
                }
                break;
            }
            b' ' if depth == 0 => {
                word = i + 1;
                cut = -1;
                args = "";
            }
            b':' if depth == 0 => {
                cut = -1;
                args = "";
            }
            _ => {}
        }
    }
    let piece = if cut < word as isize { &flat[word..] } else { &flat[word..cut as usize] };
    let piece = match (piece.find('<'), piece.rfind('>')) {
        (Some(a), Some(z)) if z > a => format!("{}{}", &piece[..a], &piece[z + 1..]),
        _ => piece.to_owned(),
    };
    let path: Vec<&str> = piece.split("::").collect();
    // cuBLAS has a "kernel" in every namespace: gemvx::kernel, dot::kernel.
    let base = if path.len() >= 2 && path[path.len() - 1] == "kernel" {
        path[path.len() - 2..].join("::")
    } else {
        path[path.len() - 1].to_owned()
    };
    let what = if GENERIC.is_match(&base) { functor(args) } else { None };
    match what {
        Some(w) => format!("{w} · {base}"),
        None if base.is_empty() => s.to_owned(),
        None => base,
    }
}

pub fn short_name(s: &str) -> String {
    if let Some(r) = s.strip_prefix("nn.Module: ") {
        return r.to_owned();
    }
    if let Some(c) = BUILTIN.captures(s) {
        return format!("{} (built-in)", &c[1]);
    }
    if let Some(r) = s.strip_prefix("autograd::engine::evaluate_function: ") {
        return format!("{r} (backward)");
    }
    // torch/nn/modules/linear.py(134): forward
    if let Some(c) = PY.captures(s) {
        return format!("{}  {}:{}", &c[4], &c[2], &c[3]);
    }
    // A C++ signature ends in its argument list. "Memcpy HtoD (Pageable ->
    // Device)" has a space before the bracket and is already readable.
    if CPP.is_match(s) && (s.contains("::") || s.starts_with("void ")) {
        return kernel_name(s);
    }
    s.to_owned()
}

#[cfg(test)]
mod tests {
    use super::short_name;

    #[test]
    fn names() {
        let a = "at::native::(anonymous namespace)::";
        for (full, want) in [
            ("void at::native::vectorized_elementwise_kernel<4, at::native::GeluCUDAKernelImpl(at::TensorIteratorBase&, at::native::GeluType)::{lambda()#2}::operator()() const::{lambda(float)#1}, std::array<char*, 2ul>, false>(int, char*)".to_owned(), "Gelu · vectorized_elementwise_kernel"),
            (format!("void {a}multi_tensor_apply_kernel<{a}TensorListMetadata<2>, {a}UnaryOpFunctor<float, 2, 1, 1>, at::native::Sqrt<float> >({a}TensorListMetadata<2>)"), "Sqrt · multi_tensor_apply_kernel"),
            ("void cutlass::Kernel2<cutlass_80_simt_sgemm_64x128_8x5_nt_align1>(cutlass_80_simt_sgemm_64x128_8x5_nt_align1::Params)".to_owned(), "sgemm_64x128_8x5_nt_align1 · Kernel2"),
            ("std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float>(cublasGemvParamsEx<int, float>)".to_owned(), "gemvx::kernel"),
            (format!("void {a}cunn_SoftMaxForwardReg<float, long, 8>(float*, float const*)"), "cunn_SoftMaxForwardReg"),
            ("ampere_sgemm_128x64_tn".to_owned(), "ampere_sgemm_128x64_tn"),
            ("Memcpy HtoD (Pageable -> Device)".to_owned(), "Memcpy HtoD (Pageable -> Device)"),
            ("torch/nn/modules/linear.py(134): forward".to_owned(), "forward  linear.py:134"),
            ("nn.Module: Linear_3".to_owned(), "Linear_3"),
            ("autograd::engine::evaluate_function: AddmmBackward0".to_owned(), "AddmmBackward0 (backward)"),
            ("aten::linear".to_owned(), "aten::linear"),
        ] {
            assert_eq!(short_name(&full), want, "{full}");
        }
    }
}
