use super::spv::{MAGIC, builtin, dec, head, op, sc};
use super::*;

/// A module of `bound` ids from (opcode, operands).
fn module(bound: u32, insts: &[(u32, &[u32])]) -> Vec<u32> {
    let mut w = vec![MAGIC, 0x10300, 0, bound, 0];
    for (o, a) in insts {
        w.push(head(*o, a.len() + 1));
        w.extend_from_slice(a);
    }
    w
}

/// The first instruction of opcode `o`, its operands.
fn find(w: &[u32], o: u32) -> Option<&[u32]> {
    let mut i = 5;
    while i < w.len() {
        let len = (w[i] >> 16) as usize;
        if w[i] & 0xffff == o {
            return Some(&w[i + 1..i + len]);
        }
        i += len;
    }
    None
}

// ids of `VERTEX`: 1 main, 2 float, 3 vec4, 4 input pointer, 5 the input, 6 void, 7 fn type, 8 label, 9 load
fn vertex() -> Vec<u32> {
    module(10, &[
        (op::ENTRY_POINT, &[0, 1, 0x6e69616d, 0, 5]),
        (op::DECORATE, &[5, dec::LOCATION, 2]),
        (op::TYPE_FLOAT, &[2, 32]),
        (op::TYPE_VECTOR, &[3, 2, 4]),
        (op::TYPE_POINTER, &[4, sc::INPUT, 3]),
        (op::VARIABLE, &[4, 5, sc::INPUT]),
        (op::TYPE_VOID, &[6]),
        (op::FUNCTION, &[6, 1, 0, 7]),
        (op::LABEL, &[8]),
        (op::LOAD, &[3, 9, 5]),
        (op::RETURN, &[]),
        (op::FUNCTION_END, &[]),
    ])
}

#[test]
fn an_integer_input_is_loaded_as_integers_and_bit_cast_back() {
    let out = vin_retype::vin_retype(&vertex(), 1 << 2, 0).unwrap().unwrap();
    // the load has a new result of the new vector type, the old id is the bit-cast
    let load = find(&out, op::LOAD).unwrap();
    let cast = find(&out, op::BITCAST).unwrap();
    assert_eq!(cast, &[3, 9, load[1]]);
    assert_ne!(load[0], 3);
    // converted instead with the bit 16 above
    let out = vin_retype::vin_retype(&vertex(), 0, 1 << 2 | 1 << 18).unwrap().unwrap();
    assert!(find(&out, op::CONVERT_S_TO_F).is_some() && find(&out, op::BITCAST).is_none());
    assert_eq!(vin_retype::vin_retype(&vertex(), 1, 0).unwrap_err(), "inputs 0x1 are not vec4 float Input variables");
    assert_eq!(vin_retype::vin_retype(&vertex(), 4, 4).unwrap_err(), "no input, or an input both uint and int");
}

#[test]
fn any_words_are_refused_not_read_past() {
    let w = vertex();
    for n in 0..w.len() {
        let cut = &w[..n];
        let _ = vin_retype::vin_retype(cut, 4, 0);
        let _ = fout::retype(cut, 1, 0);
        let _ = subgroup::single(cut);
        let _ = gs_fill::fill(cut);
        let _ = precise_depth::precise_depth(cut);
        let _ = quad_shfl::quad_shfl(cut);
        let _ = img_retype::retype(cut, 0, 1, 0);
        let _ = img_floatize::floatize(cut, 0, 1, 0, 0);
    }
    assert_eq!(vin_retype::vin_retype(&w[..4], 4, 0).unwrap_err(), "not SPIR-V");
    let mut zero = w.clone();
    zero[5] = 0;
    assert_eq!(vin_retype::vin_retype(&zero, 4, 0).unwrap_err(), "bad instruction at word 5");
    // an id past the bound marks the module
    let mut bound = w.clone();
    bound[3] = 2;
    assert!(vin_retype::vin_retype(&bound, 4, 0).is_err());
}

#[test]
fn a_pool_read_marks_its_slot_with_a_device_scope_or() {
    // 1 main, 2 uint, 3 image, 4 array, 5 array pointer, 6 the pool, 7 element pointer, 8 index, 9 void, 10 fn type, 11 label, 12 chain
    let w = module(13, &[
        (op::ENTRY_POINT, &[4, 1, 0x6e69616d, 0]),
        (op::DECORATE, &[6, dec::DESCRIPTOR_SET, 1]),
        (op::DECORATE, &[6, dec::BINDING, 0]),
        (op::TYPE_INT, &[2, 32, 0]),
        (op::TYPE_POINTER, &[5, sc::UNIFORM_CONSTANT, 4]),
        (op::VARIABLE, &[5, 6, sc::UNIFORM_CONSTANT]),
        (op::CONSTANT, &[2, 8, 7]),
        (op::TYPE_VOID, &[9]),
        (op::FUNCTION, &[9, 1, 0, 10]),
        (op::LABEL, &[11]),
        (op::ACCESS_CHAIN, &[7, 12, 6, 8]),
        (op::RETURN, &[]),
        (op::FUNCTION_END, &[]),
    ]);
    let f = pool_fb::pool_fb(&w, 1, 0, 2, 0, 2, 1).unwrap().unwrap();
    let out = f.module;
    assert_eq!((f.sites, f.early), (1, 1));
    let or = find(&out, op::ATOMIC_OR).unwrap();
    // the scope and semantics operands are ids of the constants 1 and 0
    let constant = |v: u32| {
        let mut i = 5;
        loop {
            if out[i] == head(op::CONSTANT, 4) && out[i + 3] == v {
                return out[i + 2];
            }
            i += (out[i] >> 16) as usize;
        }
    };
    assert_eq!((or[3], or[4]), (constant(1), constant(0)));
    // no pool at that binding: nothing to do, no error
    assert!(pool_fb::pool_fb(&w, 1, 5, 2, 0, 0, 1).unwrap().is_none());
}

#[test]
fn a_subgroup_of_one() {
    let w = module(9, &[
        (op::CAPABILITY, &[61]),
        (op::TYPE_BOOL, &[2]),
        (op::TYPE_INT, &[3, 32, 0]),
        (op::TYPE_VOID, &[4]),
        (op::FUNCTION, &[4, 1, 0, 5]),
        (op::LABEL, &[6]),
        (op::GROUP_ELECT, &[2, 7, 8]),
        (op::RETURN, &[]),
        (op::FUNCTION_END, &[]),
    ]);
    let (out, changed) = subgroup::single(&w);
    let out = out.unwrap().unwrap();
    assert!(changed && find(&out, op::CAPABILITY).is_none() && find(&out, op::GROUP_ELECT).is_none());
    assert_eq!(find(&out, op::COPY_OBJECT).unwrap()[1], 7);
    assert!(!subgroup::rows(&w));
    let rows = module(3, &[(op::DECORATE, &[2, dec::BUILT_IN, 40])]);
    assert!(subgroup::rows(&rows));
    assert_eq!(subgroup::single(&vertex()).0, Ok(None));
}

#[test]
fn arithmetic_feeding_the_depth_is_not_contracted() {
    // 1 depth, 2 float, 3 a, 4 b, 5 their product, 6 an unrelated sum
    let w = module(10, &[
        (op::DECORATE, &[1, dec::BUILT_IN, builtin::FRAG_DEPTH]),
        (op::FUNCTION, &[7, 8, 0, 9]),
        (op::F_MUL, &[2, 5, 3, 4]),
        (op::F_ADD, &[2, 6, 3, 4]),
        (op::STORE, &[1, 5]),
    ]);
    let out = precise_depth::precise_depth(&w).unwrap();
    assert_eq!(out.len(), w.len() + 3);
    assert_eq!(&out[5..8], &[head(op::DECORATE, 3), 5, dec::NO_CONTRACTION]);
    assert_eq!(precise_depth::precise_depth(&vertex()), None);
}

#[test]
fn a_refusal_names_its_reason() {
    assert_eq!(vin_retype::vin_retype(&[0u32; 5], 1, 0).unwrap_err(), "not SPIR-V");
}

/// `if (p) r = handle; if (q) store(r)` on a register `r` that held another value before. `straight`: the
/// second condition is the first one, written `select(p, 0, 1) == 0`; else it is another input.
fn guarded(straight: bool) -> Vec<u32> {
    // 1 int, 2 bool, 3 the block pointer, 4 c0, 5 the handle's buffer, 6 int pointer, 7 function pointer,
    // 8 the array, 9 image pointer, 10 image, 11 block type, 12 input pointer, 13 and 14 inputs
    // constants: 20 = 0, 22 = 2, 23 = 48, 24 = 1, 25 = the word of c0 that holds register 2
    // 30 main, 31.. blocks, 40.. values
    let (cond, eq) = if straight { (43, op::I_EQUAL) } else { (44, op::I_NOT_EQUAL) };
    module(70, &[
        (op::DECORATE, &[11, dec::BLOCK]),
        (op::DECORATE, &[4, dec::DESCRIPTOR_SET, 0]),
        (op::DECORATE, &[4, dec::BINDING, 1]),
        (op::DECORATE, &[5, dec::DESCRIPTOR_SET, 0]),
        (op::DECORATE, &[5, dec::BINDING, 2]),
        (op::DECORATE, &[8, dec::DESCRIPTOR_SET, 0]),
        (op::DECORATE, &[8, dec::BINDING, 3]),
        (op::TYPE_INT, &[1, 32, 0]),
        (op::TYPE_POINTER, &[3, sc::UNIFORM, 11]),
        (op::TYPE_POINTER, &[6, sc::UNIFORM, 1]),
        (op::TYPE_POINTER, &[12, sc::INPUT, 1]),
        (op::CONSTANT, &[1, 20, 0]),
        (op::CONSTANT, &[1, 22, 2]),
        (op::CONSTANT, &[1, 23, 48]),
        (op::CONSTANT, &[1, 24, 1]),
        (op::CONSTANT, &[1, 25, 33 + 2]),
        (op::VARIABLE, &[3, 4, sc::UNIFORM]),
        (op::VARIABLE, &[3, 5, sc::UNIFORM]),
        (op::VARIABLE, &[12, 13, sc::INPUT]),
        (op::VARIABLE, &[12, 14, sc::INPUT]),
        (op::VARIABLE, &[9, 8, sc::UNIFORM_CONSTANT]),
        (op::FUNCTION, &[2, 30, 0, 2]),
        (op::LABEL, &[31]),
        (op::VARIABLE, &[7, 40, sc::FUNCTION]),
        (op::LOAD, &[1, 41, 13]),
        (op::STORE, &[40, 41]),
        (op::I_EQUAL, &[2, 42, 41, 22]),
        (op::SELECT, &[1, 43, 42, 20, 24]),
        (op::LOAD, &[1, 44, 14]),
        (op::SELECTION_MERGE, &[33, 0]),
        (op::BRANCH_CONDITIONAL, &[42, 32, 33]),
        (op::LABEL, &[32]),
        (op::ACCESS_CHAIN, &[6, 45, 4, 20, 25, 20]),
        (op::LOAD, &[1, 46, 45]),
        (op::I_ADD, &[1, 47, 46, 23]),
        (op::SHIFT_RIGHT_LOGICAL, &[1, 48, 47, 22]),
        (op::ACCESS_CHAIN, &[6, 49, 5, 20, 48]),
        (op::LOAD, &[1, 50, 49]),
        (op::STORE, &[40, 50]),
        (op::BRANCH, &[33]),
        (op::LABEL, &[33]),
        (op::LOAD, &[1, 51, 40]),
        (eq, &[2, 52, cond, 20]),
        (op::SELECTION_MERGE, &[35, 0]),
        (op::BRANCH_CONDITIONAL, &[52, 34, 35]),
        (op::LABEL, &[34]),
        (op::ACCESS_CHAIN, &[9, 53, 8, 51]),
        (op::LOAD, &[10, 54, 53]),
        (op::IMAGE_WRITE, &[54, 41, 41]),
        (op::BRANCH, &[35]),
        (op::LABEL, &[35]),
        (op::RETURN, &[]),
        (op::FUNCTION_END, &[]),
    ])
}

#[test]
fn a_handle_kept_in_a_register_is_traced_by_the_branches_that_lead_to_the_store() {
    let b = cs_img_ubo::Bindings { uboptr: &[2], uboptr_regs: &[2], c0: 1, c1: (u32::MAX, &[]), noslot: &[3], used: 0b1110 };
    let (w, sites) = cs_img_ubo::rewrite(&guarded(true), &b, 32).unwrap().unwrap();
    assert_eq!(sites, [cs_img_ubo::Site { binding: 3, orig_bind: 3, ubo_reg: 2, ubo_off: 48, writes: 1 }]);
    // the store goes to the new variable
    assert!(w.windows(4).any(|w| w == [head(op::LOAD, 4), 10, 54, 70]));
    // under a condition that says nothing of the first one the register may hold the other value
    assert_eq!(cs_img_ubo::rewrite(&guarded(false), &b, 32), Ok(None));
}

#[test]
fn a_handle_s_place_in_the_shader_s_own_constants_is_read() {
    // `guarded`, with the 48 of its handle's offset loaded from component 2 of the constants' second vector
    let mut w = guarded(true);
    let at = w.windows(3).position(|w| w == [head(op::VARIABLE, 4), 3, 5]).unwrap();
    w.splice(at..at, [head(op::VARIABLE, 4), 3, 61, sc::UNIFORM]);
    let at = w.windows(3).position(|w| w == [head(op::DECORATE, 4), 5, dec::BINDING]).unwrap();
    w.splice(at..at, [head(op::DECORATE, 4), 61, dec::DESCRIPTOR_SET, 0, head(op::DECORATE, 4), 61, dec::BINDING, 4]);
    let at = w.windows(3).position(|w| w == [head(op::DECORATE, 3), 11, dec::BLOCK]).unwrap();
    w.splice(at..at, [head(op::DECORATE, 4), 64, dec::ARRAY_STRIDE, 16, head(op::MEMBER_DECORATE, 5), 11, 0, dec::OFFSET, 0]);
    let at = w.windows(4).position(|w| w == [head(op::TYPE_POINTER, 4), 3, sc::UNIFORM, 11]).unwrap();
    w.splice(at..at, [head(op::TYPE_ARRAY, 4), 64, 1, 24, head(op::TYPE_STRUCT, 3), 11, 64]);
    let at = w.windows(5).position(|w| w == [head(op::I_ADD, 5), 1, 47, 46, 23]).unwrap();
    w[at + 4] = 63;
    w.splice(at..at, [head(op::ACCESS_CHAIN, 7), 6, 62, 61, 20, 24, 22, head(op::LOAD, 4), 1, 63, 62]);
    let mut c1 = [0u8; 32];
    c1[24] = 80;
    let b = |c1| cs_img_ubo::Bindings { uboptr: &[2], uboptr_regs: &[2], c0: 1, c1, noslot: &[3], used: 0b11110 };
    let (_, sites) = cs_img_ubo::rewrite(&w, &b((4, &c1[..])), 32).unwrap().unwrap();
    assert_eq!((sites[0].ubo_reg, sites[0].ubo_off), (2, 80));
    // another layout of the block is not read
    let mut o = w.clone();
    let at = o.windows(4).position(|w| w == [head(op::DECORATE, 4), 64, dec::ARRAY_STRIDE, 16]).unwrap();
    o[at + 3] = 4;
    assert_eq!(cs_img_ubo::rewrite(&o, &b((4, &c1[..])), 32), Ok(None));
    // past the constants' end, or with none, it is not known
    assert_eq!(cs_img_ubo::rewrite(&w, &b((4, &c1[..24])), 32), Ok(None));
    assert_eq!(cs_img_ubo::rewrite(&w, &b((u32::MAX, &c1[..])), 32), Ok(None));
}

#[test]
fn an_array_with_a_copied_chain_stays() {
    let b = cs_img_ubo::Bindings { uboptr: &[2], uboptr_regs: &[2], c0: 1, c1: (u32::MAX, &[]), noslot: &[3], used: 0b1110 };
    let mut w = guarded(true);
    let at = w.windows(4).position(|w| w == [head(op::LOAD, 4), 10, 54, 53]).unwrap();
    w.splice(at..at, [head(op::COPY_OBJECT, 4), 9, 60, 53]);
    assert_eq!(cs_img_ubo::rewrite(&w, &b, 32), Ok(None));
}

/// Runs the rewrite over the compute shaders of a folder (`NOSLOT_DIR`: its `list.txt`, one line a module).
#[test]
fn corpus_noslot() {
    let Ok(dir) = std::env::var("NOSLOT_DIR") else { return };
    for l in std::fs::read_to_string(format!("{dir}/list.txt")).unwrap().lines() {
        let f: Vec<&str> = l.split(' ').collect();
        let num = |s: &str| -> Vec<i64> { if s == "-" { vec![] } else { s.split(',').map(|x| x.parse().unwrap()).collect() } };
        let u: Vec<u32> = num(f[1]).iter().map(|&x| x as u32).collect();
        let g: Vec<i16> = num(f[2]).iter().map(|&x| x as i16).collect();
        let ns: Vec<u32> = f[4].split(',').map(|x| x.split(':').next().unwrap().parse().unwrap()).collect();
        let w: Vec<u32> = std::fs::read(format!("{dir}/{}", f[0])).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        // the binding of the shader's own constants and their bytes in hex
        let (at, hex) = f.get(6).and_then(|x| x.split_once(':')).unwrap_or(("4294967295", ""));
        let c1: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
        let b = cs_img_ubo::Bindings { uboptr: &u, uboptr_regs: &g, c0: f[3].parse().unwrap_or(u32::MAX), c1: (at.parse().unwrap(), &c1), noslot: &ns, used: f[5].parse().unwrap() };
        match cs_img_ubo::rewrite(&w, &b, 32) {
            Ok(Some((o, s))) => {
                std::fs::write(format!("{dir}/out-{}", f[0]), o.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                let um = s.iter().filter(|x| ns_float(&f, x.orig_bind)).fold(0u64, |m, x| m | 1 << x.binding);
                if um != 0 {
                    match img_retype::retype(&o, 0, um, 0) {
                        Ok(Some(o)) => std::fs::write(format!("{dir}/uint-{}", f[0]), o.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap(),
                        e => println!("RETYPE {} {:?}", f[0], e.err()),
                    }
                }
                println!("OK {} -> {} sites {:?}", f[..6].join(" "), s.len(), s.iter().map(|x| (x.binding, x.orig_bind, x.ubo_reg, x.ubo_off, x.writes)).collect::<Vec<_>>());
            }
            Ok(None) => println!("NONE {}", f[..6].join(" ")),
            Err(e) => println!("ERR {}: {e}", f[0]),
        }
    }
}

/// flags 8: a float image of unknown format
fn ns_float(f: &[&str], b: u32) -> bool {
    f[4].split(',').any(|x| x == format!("{b}:5:8"))
}
