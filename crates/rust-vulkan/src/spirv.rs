//! A small SPIR-V reader: finds a compute shader's storage buffers, push constants,
//! workgroup size and shared memory, so that pipelines get the right layout and dispatches
//! can be checked against the kernel's interface (as `cuFuncGetParamInfo` does for CUDA).
//!
//! Supported interface (anything else is rejected with a message):
//! * storage buffers in set 0 with bindings `0..n`, each a block with one runtime array of
//!   32-bit scalars or vectors of them (`buffer B { float x[]; }`, `vec4 x[]`, `uint x[]`);
//! * at most one push-constant block of 32-bit scalars at offsets 0, 4, 8, …;
//! * one `GLCompute` entry point `main` with a literal `local_size`.

use crate::Scalar;
use std::collections::HashMap;

/// What a kernel expects from a dispatch.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Reflection {
    /// The element type of binding `i`.
    pub(crate) bindings: Vec<Scalar>,
    /// Whether the kernel may read and may write binding `i` (GLSL `readonly` / `writeonly`, the
    /// SPIR-V decorations `NonWritable` / `NonReadable`; without them, both).
    pub(crate) access: Vec<Access>,
    /// The push constants in order (4 bytes each).
    pub(crate) push: Vec<Scalar>,
    /// `local_size_x/y/z`.
    pub(crate) workgroup: [u32; 3],
    /// Bytes of `shared` (workgroup) memory.
    pub(crate) shared_bytes: u64,
    /// Whether the module declares an integer dot product capability (`DotProduct*`, from
    /// `SPV_KHR_integer_dot_product`): the device must have enabled the feature.
    pub(crate) integer_dot_product: bool,
}

const MAGIC: u32 = 0x0723_0203;

/// How a kernel uses a storage buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Access {
    pub(crate) read: bool,
    pub(crate) write: bool,
}

/// `DotProductInputAll`, `DotProductInput4x8Bit`, `DotProductInput4x8BitPacked`, `DotProduct`.
const DOT_PRODUCT_CAPABILITIES: std::ops::RangeInclusive<u32> = 6016..=6019;

mod op {
    pub const CAPABILITY: u32 = 17;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const CONSTANT: u32 = 43;
    pub const VARIABLE: u32 = 59;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const EXECUTION_MODE_ID: u32 = 331;
}

mod class {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const UNIFORM: u32 = 2;
    pub const WORKGROUP: u32 = 4;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_BUFFER: u32 = 12;
}

mod deco {
    pub const NON_WRITABLE: u32 = 24;
    pub const NON_READABLE: u32 = 25;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
}

const GL_COMPUTE: u32 = 5;
const LOCAL_SIZE: u32 = 17;
const LOCAL_SIZE_ID: u32 = 38;

#[derive(Clone, Debug)]
enum Type {
    Bool,
    Int { width: u32, signed: bool },
    Float { width: u32 },
    Vector { component: u32, count: u32 },
    Array { element: u32, length: u32 },
    RuntimeArray { element: u32 },
    Struct { members: Vec<u32> },
    Pointer { pointee: u32 },
}

/// Reads the interface of a compute shader. Errors are messages for [`crate::Error::Compile`].
pub(crate) fn reflect(words: &[u32]) -> Result<Reflection, String> {
    if words.len() < 5 || words[0] != MAGIC {
        return Err("not a SPIR-V module".into());
    }
    let mut types: HashMap<u32, Type> = HashMap::new();
    let mut constants: HashMap<u32, u32> = HashMap::new();
    let mut variables: Vec<(u32, u32, u32)> = Vec::new(); // (pointer type, id, class)
    let mut bindings: HashMap<u32, u32> = HashMap::new();
    let mut sets: HashMap<u32, u32> = HashMap::new();
    let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut entries: Vec<(u32, u32, String)> = Vec::new();
    let mut local_size: Option<[u32; 3]> = None;
    let mut local_size_ids: Option<[u32; 3]> = None;

    let mut integer_dot_product = false;
    // ids (variables or block types) decorated NonWritable / NonReadable
    let (mut non_writable, mut non_readable) = (std::collections::HashSet::new(), std::collections::HashSet::new());
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let opcode = words[i] & 0xffff;
        if count == 0 || i + count > words.len() {
            return Err(format!("malformed instruction at word {i}"));
        }
        let o = &words[i + 1..i + count];
        let need = |n: usize| if o.len() < n { Err(format!("truncated instruction {opcode} at word {i}")) } else { Ok(()) };
        match opcode {
            op::CAPABILITY => {
                need(1)?;
                integer_dot_product |= DOT_PRODUCT_CAPABILITIES.contains(&o[0]);
            }
            op::ENTRY_POINT => {
                need(3)?;
                entries.push((o[0], o[1], literal_string(&o[2..])));
            }
            op::EXECUTION_MODE => {
                need(2)?;
                if o[1] == LOCAL_SIZE {
                    need(5)?;
                    local_size = Some([o[2], o[3], o[4]]);
                }
            }
            op::EXECUTION_MODE_ID => {
                need(2)?;
                if o[1] == LOCAL_SIZE_ID {
                    need(5)?;
                    local_size_ids = Some([o[2], o[3], o[4]]);
                }
            }
            op::TYPE_BOOL => {
                need(1)?;
                types.insert(o[0], Type::Bool);
            }
            op::TYPE_INT => {
                need(3)?;
                types.insert(o[0], Type::Int { width: o[1], signed: o[2] != 0 });
            }
            op::TYPE_FLOAT => {
                need(2)?;
                types.insert(o[0], Type::Float { width: o[1] });
            }
            op::TYPE_VECTOR => {
                need(3)?;
                types.insert(o[0], Type::Vector { component: o[1], count: o[2] });
            }
            op::TYPE_ARRAY => {
                need(3)?;
                types.insert(o[0], Type::Array { element: o[1], length: o[2] });
            }
            op::TYPE_RUNTIME_ARRAY => {
                need(2)?;
                types.insert(o[0], Type::RuntimeArray { element: o[1] });
            }
            op::TYPE_STRUCT => {
                need(1)?;
                types.insert(o[0], Type::Struct { members: o[1..].to_vec() });
            }
            op::TYPE_POINTER => {
                need(3)?;
                types.insert(o[0], Type::Pointer { pointee: o[2] });
            }
            op::CONSTANT => {
                need(3)?;
                constants.insert(o[1], o[2]);
            }
            op::VARIABLE => {
                need(3)?;
                variables.push((o[0], o[1], o[2]));
            }
            op::DECORATE => {
                need(2)?;
                match o[1] {
                    deco::BINDING => {
                        need(3)?;
                        bindings.insert(o[0], o[2]);
                    }
                    deco::DESCRIPTOR_SET => {
                        need(3)?;
                        sets.insert(o[0], o[2]);
                    }
                    deco::NON_WRITABLE => {
                        non_writable.insert(o[0]);
                    }
                    deco::NON_READABLE => {
                        non_readable.insert(o[0]);
                    }
                    _ => {}
                }
            }
            op::MEMBER_DECORATE => {
                need(3)?;
                match o[2] {
                    deco::OFFSET => {
                        need(4)?;
                        offsets.insert((o[0], o[1]), o[3]);
                    }
                    // a block's (single) member: the access of the whole buffer
                    deco::NON_WRITABLE => {
                        non_writable.insert(o[0]);
                    }
                    deco::NON_READABLE => {
                        non_readable.insert(o[0]);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        i += count;
    }

    match entries.as_slice() {
        [(GL_COMPUTE, _, name)] if name == "main" => {}
        _ => return Err("the module must have exactly one compute entry point, `main`".into()),
    }
    let workgroup = match (local_size, local_size_ids) {
        (Some(s), _) => s,
        (None, Some(ids)) => {
            let mut s = [0; 3];
            for (k, id) in ids.iter().enumerate() {
                s[k] = *constants.get(id).ok_or("local_size_id is not a constant")?;
            }
            s
        }
        (None, None) => return Err("no local_size".into()),
    };

    let pointee = |ptr: u32| match types.get(&ptr) {
        Some(Type::Pointer { pointee }) => Ok(*pointee),
        _ => Err("a variable without a pointer type".to_string()),
    };
    let mut buffers: Vec<(u32, Scalar, Access)> = Vec::new();
    let mut push: Option<Vec<Scalar>> = None;
    let mut shared_bytes = 0u64;
    for &(ptr, id, class) in &variables {
        match class {
            class::STORAGE_BUFFER => {
                let set = sets.get(&id).copied().unwrap_or(0);
                if set != 0 {
                    return Err(format!("storage buffers must be in set 0, not {set}"));
                }
                let binding = *bindings.get(&id).ok_or("a storage buffer without a binding")?;
                let block = pointee(ptr)?;
                let scalar = buffer_element(&types, block).ok_or_else(|| format!("binding {binding}: only blocks with one runtime array of 32-bit scalars or vectors are supported"))?;
                let access = Access { read: !(non_readable.contains(&id) || non_readable.contains(&block)), write: !(non_writable.contains(&id) || non_writable.contains(&block)) };
                buffers.push((binding, scalar, access));
            }
            class::PUSH_CONSTANT => {
                if push.is_some() {
                    return Err("more than one push-constant block".into());
                }
                let block = pointee(ptr)?;
                let Some(Type::Struct { members }) = types.get(&block) else {
                    return Err("the push constants are not a block".into());
                };
                let mut list = Vec::new();
                for (m, ty) in members.iter().enumerate() {
                    let scalar = scalar_of(&types, *ty, false).ok_or_else(|| format!("push constant {m}: only 32-bit scalars are supported"))?;
                    if offsets.get(&(block, m as u32)) != Some(&(4 * m as u32)) {
                        return Err(format!("push constant {m} is not at offset {}", 4 * m));
                    }
                    list.push(scalar);
                }
                push = Some(list);
            }
            class::WORKGROUP => {
                shared_bytes += size_of_type(&types, &constants, pointee(ptr)?).ok_or("a shared variable of unsupported type")?;
            }
            class::UNIFORM => return Err("uniform buffers are not supported; use push constants".into()),
            class::UNIFORM_CONSTANT => return Err("images and samplers are not supported".into()),
            _ => {}
        }
    }
    buffers.sort_by_key(|b| b.0);
    for (k, (binding, _, _)) in buffers.iter().enumerate() {
        if *binding as usize != k {
            return Err(format!("bindings must be 0, 1, 2, … without gaps or repeats (found {binding} at position {k})"));
        }
    }
    Ok(Reflection { access: buffers.iter().map(|b| b.2).collect(), bindings: buffers.into_iter().map(|b| b.1).collect(), push: push.unwrap_or_default(), workgroup, shared_bytes, integer_dot_product })
}

/// The element scalar of a storage block `{ T x[]; }`.
fn buffer_element(types: &HashMap<u32, Type>, block: u32) -> Option<Scalar> {
    let Type::Struct { members } = types.get(&block)? else { return None };
    let [member] = members.as_slice() else { return None };
    let Type::RuntimeArray { element } = types.get(member)? else { return None };
    scalar_of(types, *element, true)
}

/// A 32-bit int/float type (or, with `vectors`, a vector of one) as a [`Scalar`].
fn scalar_of(types: &HashMap<u32, Type>, ty: u32, vectors: bool) -> Option<Scalar> {
    match types.get(&ty)? {
        Type::Int { width: 32, signed: false } => Some(Scalar::U32),
        Type::Int { width: 32, signed: true } => Some(Scalar::I32),
        Type::Float { width: 32 } => Some(Scalar::F32),
        Type::Vector { component, .. } if vectors => scalar_of(types, *component, false),
        _ => None,
    }
}

/// The size of a shared-memory type (tight packing: a lower bound on what the driver uses).
fn size_of_type(types: &HashMap<u32, Type>, constants: &HashMap<u32, u32>, ty: u32) -> Option<u64> {
    Some(match types.get(&ty)? {
        Type::Bool => 4,
        Type::Int { width, .. } | Type::Float { width } => u64::from(*width / 8),
        Type::Vector { component, count } => size_of_type(types, constants, *component)? * u64::from(*count),
        Type::Array { element, length } => size_of_type(types, constants, *element)? * u64::from(*constants.get(length)?),
        Type::Struct { members } => members.iter().map(|m| size_of_type(types, constants, *m)).sum::<Option<u64>>()?,
        Type::RuntimeArray { .. } | Type::Pointer { .. } => return None,
    })
}

/// A SPIR-V literal string: UTF-8 bytes packed little-endian, NUL-terminated.
fn literal_string(words: &[u32]) -> String {
    let mut bytes = Vec::new();
    'outer: for w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                break 'outer;
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Assembles instructions into a module.
    fn module(instructions: &[&[u32]]) -> Vec<u32> {
        let mut w = vec![MAGIC, 0x0001_0500, 0, 100, 0];
        for ins in instructions {
            w.push(((ins.len() as u32) << 16) | ins[0]);
            w.extend_from_slice(&ins[1..]);
        }
        w
    }

    const MAIN: u32 = u32::from_le_bytes(*b"main");

    #[test]
    fn reads_buffers_push_constants_and_workgroup() {
        let w = module(&[
            &[op::ENTRY_POINT, GL_COMPUTE, 1, MAIN, 0],
            &[op::EXECUTION_MODE, 1, LOCAL_SIZE, 16, 8, 1],
            &[op::DECORATE, 20, deco::BINDING, 1],
            &[op::DECORATE, 20, deco::DESCRIPTOR_SET, 0],
            &[op::DECORATE, 21, deco::BINDING, 0],
            // binding 0 (variable 21, block 9) readonly on its member, binding 1 (variable 20) writeonly
            &[op::MEMBER_DECORATE, 9, 0, deco::NON_WRITABLE],
            &[op::DECORATE, 20, deco::NON_READABLE],
            &[op::MEMBER_DECORATE, 13, 0, deco::OFFSET, 0],
            &[op::MEMBER_DECORATE, 13, 1, deco::OFFSET, 4],
            &[op::TYPE_INT, 2, 32, 0],
            &[op::TYPE_FLOAT, 3, 32],
            &[op::TYPE_VECTOR, 4, 3, 4],
            &[op::TYPE_RUNTIME_ARRAY, 5, 4],
            &[op::TYPE_STRUCT, 6, 5],
            &[op::TYPE_POINTER, 7, class::STORAGE_BUFFER, 6],
            &[op::TYPE_RUNTIME_ARRAY, 8, 2],
            &[op::TYPE_STRUCT, 9, 8],
            &[op::TYPE_POINTER, 10, class::STORAGE_BUFFER, 9],
            &[op::TYPE_STRUCT, 13, 2, 3],
            &[op::TYPE_POINTER, 14, class::PUSH_CONSTANT, 13],
            &[op::CONSTANT, 2, 30, 64],
            &[op::TYPE_ARRAY, 15, 3, 30],
            &[op::TYPE_POINTER, 16, class::WORKGROUP, 15],
            &[op::VARIABLE, 7, 20, class::STORAGE_BUFFER],
            &[op::VARIABLE, 10, 21, class::STORAGE_BUFFER],
            &[op::VARIABLE, 14, 22, class::PUSH_CONSTANT],
            &[op::VARIABLE, 16, 23, class::WORKGROUP],
        ]);
        let r = reflect(&w).unwrap();
        let access = vec![Access { read: true, write: false }, Access { read: false, write: true }];
        assert_eq!(r, Reflection { bindings: vec![Scalar::U32, Scalar::F32], access, push: vec![Scalar::U32, Scalar::F32], workgroup: [16, 8, 1], shared_bytes: 256, integer_dot_product: false });
    }

    #[test]
    fn notes_integer_dot_product_capabilities() {
        let base: [&[u32]; 3] = [&[op::CAPABILITY, 1], &[op::ENTRY_POINT, GL_COMPUTE, 1, MAIN, 0], &[op::EXECUTION_MODE, 1, LOCAL_SIZE, 1, 1, 1]];
        assert!(!reflect(&module(&base)).unwrap().integer_dot_product, "Shader alone");
        for cap in 6016..=6019 {
            let mut all: Vec<&[u32]> = base.to_vec();
            let ins = [op::CAPABILITY, cap];
            all.insert(1, &ins);
            assert!(reflect(&module(&all)).unwrap().integer_dot_product, "capability {cap}");
        }
    }

    #[test]
    fn rejects_unsupported_interfaces() {
        let head: [&[u32]; 2] = [&[op::ENTRY_POINT, GL_COMPUTE, 1, MAIN, 0], &[op::EXECUTION_MODE, 1, LOCAL_SIZE, 1, 1, 1]];
        let with = |extra: &[&[u32]]| {
            let mut all: Vec<&[u32]> = head.to_vec();
            all.extend_from_slice(extra);
            reflect(&module(&all)).unwrap_err()
        };
        assert!(reflect(&[1, 2, 3]).unwrap_err().contains("not a SPIR-V"));
        assert!(reflect(&module(&[])).unwrap_err().contains("entry point"));
        assert!(reflect(&module(&[head[0]])).unwrap_err().contains("local_size"));
        let gap = with(&[
            &[op::DECORATE, 20, deco::BINDING, 1],
            &[op::TYPE_FLOAT, 3, 32],
            &[op::TYPE_RUNTIME_ARRAY, 5, 3],
            &[op::TYPE_STRUCT, 6, 5],
            &[op::TYPE_POINTER, 7, class::STORAGE_BUFFER, 6],
            &[op::VARIABLE, 7, 20, class::STORAGE_BUFFER],
        ]);
        assert!(gap.contains("without gaps"), "{gap}");
        let set = with(&[&[op::DECORATE, 20, deco::DESCRIPTOR_SET, 1], &[op::TYPE_POINTER, 7, class::STORAGE_BUFFER, 6], &[op::VARIABLE, 7, 20, class::STORAGE_BUFFER]]);
        assert!(set.contains("set 0"), "{set}");
        let uniform = with(&[&[op::TYPE_POINTER, 7, class::UNIFORM, 6], &[op::VARIABLE, 7, 20, class::UNIFORM]]);
        assert!(uniform.contains("uniform"), "{uniform}");
        let f64_push = with(&[
            &[op::TYPE_FLOAT, 3, 64],
            &[op::TYPE_STRUCT, 13, 3],
            &[op::MEMBER_DECORATE, 13, 0, deco::OFFSET, 0],
            &[op::TYPE_POINTER, 14, class::PUSH_CONSTANT, 13],
            &[op::VARIABLE, 14, 22, class::PUSH_CONSTANT],
        ]);
        assert!(f64_push.contains("32-bit"), "{f64_push}");
        let truncated = module(&[&[op::ENTRY_POINT, GL_COMPUTE, 1, MAIN, 0]]);
        let mut bad = truncated.clone();
        bad.push(10 << 16 | op::TYPE_INT);
        assert!(reflect(&bad).unwrap_err().contains("malformed"));
    }
}
