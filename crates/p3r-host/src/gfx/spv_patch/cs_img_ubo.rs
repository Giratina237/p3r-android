//! Compute shaders whose bindless storage image handles come from constant byte offsets of a buffer whose
//! address is in the constant buffer (`c0[33 + reg]`). The translator cannot trace through those global
//! loads, so it emits a 32-element storage image array that the build marks as unbound. Each access chain
//! into it that is resolved here becomes a scalar storage image variable at a set 0 binding, which the
//! replay binds from the handle at (`reg`, `off`).

use super::spv::{Emit, Ids, Module, Rewrite, dec, header, head, is_access_chain, op, refuse, sc};

const GLSL_U_MIN: u32 = 38;
const GLSL_S_MIN: u32 = 39;
const MAX_SITES: usize = 32;
/// The texture ID's bits in a handle.
const TEX_ID: u32 = 0xfffff;
/// The last element of the arrays the build marks unbound.
const LAST: u32 = 31;

/// The C's `vka_csimg_site`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    pub binding: u32,
    pub orig_bind: u32,
    pub ubo_reg: i16,
    pub ubo_off: u16,
    pub writes: u8,
}

/// What the module's bindings are.
#[derive(Clone, Copy)]
pub struct Bindings<'a> {
    /// Bindings of the buffers read through an address, and the register of each.
    pub uboptr: &'a [u32],
    pub uboptr_regs: &'a [i16],
    pub c0: u32,
    /// The binding of the shader's own constants and their bytes, which no one changes; `u32::MAX`: none.
    pub c1: (u32, &'a [u8]),
    /// Bindings of the arrays the build marked unbound.
    pub noslot: &'a [u32],
    /// Bindings below 64 that are taken.
    pub used: u64,
}

/// The blocks of the module's functions and the stores into its function variables: which stores a load
/// of such a variable can read.
#[derive(Default)]
struct Flow {
    /// The word each block starts at, in order, and the word past the last one.
    start: Vec<usize>,
    /// The blocks that branch to each block.
    preds: Vec<Vec<usize>>,
    /// A block's conditional branch: the condition and the blocks it goes to when true and when false.
    cond: Vec<Option<(u32, usize, usize)>>,
    /// The block whose merge instruction names each block: it comes before it on every path.
    header: Vec<Option<usize>>,
    /// Whether a block starts a function: a variable has no value before it.
    entry: Vec<bool>,
    /// (variable, word, value) of every store, sorted.
    stores: Vec<(u32, usize, u32)>,
    /// Variables used by something else than a load or a store of the whole.
    other: Vec<u32>,
}

impl Flow {
    fn of(m: &Module, first_fn: usize) -> Result<Flow, String> {
        let mut f = Flow::default();
        let mut label = m.ids(0usize)?; // 1 + the block of a label
        let mut vars = m.ids(false)?;
        let mut edges: Vec<(usize, u32)> = Vec::new();
        let mut conds: Vec<(usize, u32, u32, u32)> = Vec::new();
        let mut merges: Vec<(usize, u32)> = Vec::new();
        // a selector of 64 bits has literals of two words, which are not told apart here
        let mut wide = false;
        for x in m.insts(5) {
            let x = x?;
            wide |= x.op == op::TYPE_INT && x.len >= 3 && m.at(x.i + 2) > 32;
        }
        let mut starts = false;
        for x in m.insts(first_fn) {
            let x = x?;
            let a = |k| m.at(x.i + k);
            match x.op {
                op::FUNCTION => starts = true,
                op::LABEL if x.len >= 2 => {
                    f.start.push(x.i);
                    f.entry.push(starts);
                    starts = false;
                    label.set(a(1), f.start.len());
                }
                op::VARIABLE if x.len >= 4 => vars.set(a(2), true),
                op::BRANCH if x.len >= 2 => edges.push((f.start.len(), a(1))),
                op::BRANCH_CONDITIONAL if x.len >= 4 => {
                    edges.extend([(f.start.len(), a(2)), (f.start.len(), a(3))]);
                    conds.push((f.start.len(), a(1), a(2), a(3)));
                }
                op::SELECTION_MERGE | op::LOOP_MERGE if x.len >= 3 => merges.push((f.start.len(), a(1))),
                // the default, then a literal of one word and a label each
                op::SWITCH if x.len >= 3 => {
                    if wide {
                        refuse!("a switch in a module with 64-bit integers");
                    }
                    edges.push((f.start.len(), a(2)));
                    edges.extend((4..x.len).step_by(2).map(|k| (f.start.len(), a(k))));
                }
                op::STORE if x.len >= 3 && vars.peek(a(1)) => {
                    f.stores.push((a(1), x.i, a(2)));
                    if vars.peek(a(2)) {
                        f.other.push(a(2));
                    }
                }
                op::LOAD => {}
                _ => f.other.extend((1..x.len).map(a).filter(|&id| vars.peek(id))),
            }
        }
        f.start.push(m.nw());
        f.preds = vec![Vec::new(); f.entry.len()];
        for (from, to) in edges {
            let to = label.peek(to);
            if from == 0 || to == 0 {
                refuse!("a branch outside a block");
            }
            f.preds[to - 1].push(from - 1);
        }
        f.cond = vec![None; f.entry.len()];
        for (b, c, yes, no) in conds {
            f.cond[b - 1] = (yes != no).then(|| (c, label.get(yes) - 1, label.get(no) - 1));
        }
        f.header = vec![None; f.entry.len()];
        for (b, to) in merges {
            if b == 0 || label.peek(to) == 0 {
                refuse!("a merge outside a block");
            }
            f.header[label.get(to) - 1] = Some(b - 1);
        }
        f.stores.sort_unstable();
        f.other.sort_unstable();
        Ok(f)
    }

    /// The last value stored into `var` between two words.
    fn last(&self, var: u32, from: usize, to: usize) -> Option<u32> {
        let n = self.stores.partition_point(|&(v, at, _)| (v, at) < (var, to));
        let &(v, at, value) = self.stores.get(n.checked_sub(1)?)?;
        (v == var && at >= from).then_some(value)
    }

    fn home(&self, at: usize) -> Option<usize> {
        self.start.partition_point(|&s| s <= at).checked_sub(1)
    }

    /// What the branch from `p` to `b` says of a condition.
    fn says(&self, p: usize, b: usize, root: &impl Fn(u32) -> (u32, bool)) -> Option<(u32, bool)> {
        let (c, yes, _) = self.cond[p]?;
        let (id, straight) = root(c);
        Some((id, straight == (yes == b)))
    }

    /// The conditions known to hold in the block of word `at`: those of the branches every path to it takes.
    /// `root`: the boolean a condition is made of, and whether it is that one (true) or its opposite.
    fn facts(&self, at: usize, root: &impl Fn(u32) -> (u32, bool)) -> Vec<(u32, bool)> {
        let mut out = Vec::new();
        let Some(mut b) = self.home(at) else { return out };
        loop {
            let only = if let [p] = self.preds[b][..] { Some(p) } else { None };
            // blocks stand after the blocks that come before them on every path
            let Some(p) = only.or(self.header[b]).filter(|&p| p < b) else { return out };
            if only.is_some() {
                out.extend(self.says(p, b, root));
            }
            b = p;
        }
    }

    /// Every value a load of `var` at word `at` can read, each with whether what is known of the
    /// conditions still held there; none when it may read one that was not stored. `against`: a condition is
    /// known to be the other way, so the path is not taken. A path that goes back into an earlier turn of a
    /// loop leaves what is known behind: it was another turn's.
    fn reaching(&self, var: u32, at: usize, against: &impl Fn(u32, bool) -> bool, held: bool, root: &impl Fn(u32) -> (u32, bool)) -> Option<Vec<(u32, bool)>> {
        if self.other.binary_search(&var).is_ok() {
            return None;
        }
        let home = self.home(at)?;
        let mut out = Vec::new();
        let mut seen = vec![[false; 2]; self.entry.len()];
        // the load's own block is looked at again, whole, when a loop comes back to it
        let mut todo = vec![(home, at, held)];
        while let Some((b, to, held)) = todo.pop() {
            if let Some(v) = self.last(var, *self.start.get(b)?, to) {
                if !out.contains(&(v, held)) {
                    out.push((v, held));
                }
                continue;
            }
            // the function's start, or a block whose way in was not understood
            if *self.entry.get(b)? || self.preds[b].is_empty() {
                return None;
            }
            for &p in &self.preds[b] {
                let held = held && p < b;
                if held && self.says(p, b, root).is_some_and(|(id, is)| against(id, is)) {
                    continue;
                }
                if !std::mem::replace(&mut seen[p][usize::from(held)], true) {
                    todo.push((p, self.start[p + 1], held));
                }
            }
        }
        (!out.is_empty()).then_some(out)
    }
}

/// The module's definitions that an image index or a handle offset is traced through.
struct Defs<'m, 'a> {
    m: &'m Module<'a>,
    flow: Flow,
    at: Ids<'m, usize>,
    constant: Ids<'m, Option<u32>>,
    /// Variables no store of the shader changes: the inputs and the uniform blocks.
    fixed: Ids<'m, bool>,
    c0: u32,
    /// The variable of the shader's own constants (0: none), and their bytes.
    c1: (u32, &'m [u8]),
}

impl Defs<'_, '_> {
    /// The instruction that defines `id`: its opcode and words.
    fn of(&self, id: u32) -> Option<(u32, &[u32])> {
        let at = self.at.peek(id);
        if at == 0 {
            return None;
        }
        let x = self.m.inst(at).ok()?;
        Some((x.op, self.m.words(x)))
    }

    fn value(&self, id: u32) -> Option<u32> {
        self.constant.peek(id)
    }

    /// A constant, or a word of the shader's own constants: `{c1, 0, <vec4>, <component>}`, loaded.
    fn known(&self, mut id: u32) -> Option<u32> {
        for _ in 0..4 {
            if let Some(v) = self.value(id) {
                return Some(v);
            }
            match self.of(id)? {
                (op::BITCAST, d) if d.len() == 4 => id = d[3],
                (op::LOAD, d) if d.len() >= 4 => {
                    let (op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, c) = self.of(d[3])? else { return None };
                    if c.len() != 7 || self.c1.0 == 0 || c[3] != self.c1.0 || self.value(c[4]) != Some(0) {
                        return None;
                    }
                    let (vec, part) = (self.value(c[5])? as usize, self.value(c[6])? as usize);
                    let at = vec.checked_mul(16)?.checked_add(part.checked_mul(4)?)?;
                    let b = self.c1.1.get(at..at.checked_add(4)?)?;
                    return (part < 4).then(|| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                }
                _ => return None,
            }
        }
        None
    }

    /// The other operand of a mask that is a constant `ok` takes.
    fn unmasked(&self, d: &[u32], ok: impl Fn(u32) -> bool) -> Option<u32> {
        match (self.value(d[3]), self.value(d[4])) {
            (None, Some(m)) if ok(m) => Some(d[3]),
            (Some(m), None) if ok(m) => Some(d[4]),
            _ => None,
        }
    }

    /// `{c0, 0, <word>, 0}`: the constant buffer word an access chain reads.
    fn c0_word(&self, d: &[u32]) -> Option<u32> {
        (d.len() == 7 && d[3] == self.c0 && self.value(d[4]) == Some(0) && self.value(d[6]) == Some(0)).then(|| self.value(d[5]))?
    }

    /// The c0 word a value was loaded from, through bit-casts, a load and the mask that aligns an address
    /// down to the storage buffer alignment.
    fn c0_source(&self, mut id: u32) -> Option<u32> {
        for _ in 0..8 {
            let (o, d) = self.of(id)?;
            match (o, d.len()) {
                (op::BITCAST, 4) | (op::LOAD, 4..) => id = d[3],
                (op::BITWISE_AND, 5) => id = self.unmasked(d, |m| m.wrapping_neg().is_power_of_two())?,
                (op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, _) => return self.c0_word(d),
                _ => return None,
            }
        }
        None
    }

    /// The byte offset behind `buffer[index]`: `((c0[33 + reg] + off) - base) >> 2`.
    fn offset(&self, mut id: u32, reg: i16) -> Option<u32> {
        let word = 33 + i32::from(reg);
        let (mut off, mut sub, mut shifted) = (0u32, 0, false);
        for _ in 0..12 {
            let (o, d) = self.of(id)?;
            match (o, d.len()) {
                (op::BITCAST, 4) | (op::LOAD, 4..) => id = d[3],
                (op::SHIFT_RIGHT_LOGICAL, 5) if !shifted && self.value(d[4]) == Some(2) => {
                    shifted = true;
                    id = d[3];
                }
                // (base + off) - base: the subtrahend is checked below
                (op::I_SUB, 5) if shifted && sub == 0 => (sub, id) = (d[4], d[3]),
                // bytes: a constant added after the shift would be words
                (op::I_ADD, 5) if shifted => {
                    let (c, rest) = match (self.known(d[4]), self.known(d[3])) {
                        (Some(c), _) => (c, d[3]),
                        (None, Some(c)) => (c, d[4]),
                        _ => return None,
                    };
                    off = off.wrapping_add(c);
                    id = rest;
                }
                (op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, _) => {
                    let ok = self.c0_word(d) == Some(word as u32)
                        && shifted
                        && off <= 0xFFFF
                        && (sub == 0 || self.c0_source(sub).map(|w| w as i32) == Some(word));
                    return ok.then_some(off);
                }
                _ => return None,
            }
        }
        None
    }

    /// The boolean a condition is made of, and whether the condition is it (true) or its opposite: through
    /// negations and through `select(c, 0, x) != 0`, which is how the translator carries a predicate.
    fn root(&self, mut id: u32) -> (u32, bool) {
        let mut straight = true;
        for _ in 0..8 {
            let Some((o, d)) = self.of(id) else { break };
            match (o, d.len()) {
                (op::LOGICAL_NOT, 4) => (id, straight) = (d[3], !straight),
                (op::I_NOT_EQUAL | op::I_EQUAL, 5) if self.value(d[4]) == Some(0) => {
                    let Some((op::SELECT, s @ [_, _, _, _, _, _])) = self.of(d[3]) else { break };
                    let (Some(yes), Some(no)) = (self.value(s[4]), self.value(s[5])) else { break };
                    if (yes == 0) == (no == 0) {
                        break;
                    }
                    straight = straight == ((yes != 0) == (o == op::I_NOT_EQUAL));
                    id = s[3];
                }
                _ => break,
            }
        }
        (id, straight)
    }

    /// Whether two values are the same expression: the translator repeats a comparison and what it compares.
    /// A load counts only from an input or a uniform block, which no store of the shader changes.
    fn same(&self, a: u32, b: u32, depth: u32) -> bool {
        if a == b {
            return true;
        }
        let (Some((o, x)), Some((p, y))) = (self.of(a), self.of(b)) else { return false };
        if depth > 12 || o != p || x.len() != y.len() || x.len() < 4 || x[1] != y[1] {
            return false;
        }
        match o {
            op::LOAD => self.of(x[3]).is_some_and(|(c, d)| c == op::ACCESS_CHAIN && self.fixed.peek(d[3])) && x[4..] == y[4..] && self.same(x[3], y[3], depth + 1),
            op::BITCAST | op::ACCESS_CHAIN | op::I_ADD | op::I_SUB | op::BITWISE_AND | op::SHIFT_RIGHT_LOGICAL | op::I_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL => {
                x[3..].iter().zip(&y[3..]).all(|(&x, &y)| self.same(x, y, depth + 1))
            }
            _ => false,
        }
    }

    /// (`reg`, byte offset) of the handle an image array is indexed by, at the access chain at word `at`.
    fn handle(&self, id: u32, at: usize, uboptr_reg: &Ids<Option<i16>>) -> Option<(i16, u32)> {
        let root = |c| self.root(c);
        let mut found = None;
        let mut facts = None;
        // The handle may pass through variables, where the translator kept a register. The register is used
        // again for other values, and `if (p) r = handle; .. if (p) store(r)` has a path on which it holds
        // one of them, which the second `if` does not take. On every path left it must be the same handle.
        let mut todo = vec![(id, true)];
        let mut seen: Vec<(u32, bool)> = Vec::new();
        while let Some((id, held)) = todo.pop() {
            match self.source(id, uboptr_reg)? {
                Source::Handle(reg, off) => {
                    if *found.get_or_insert((reg, off)) != (reg, off) {
                        return None;
                    }
                }
                Source::Variable(load, var) => {
                    if seen.contains(&(load, held)) {
                        continue;
                    }
                    if seen.len() >= 64 {
                        return None;
                    }
                    seen.push((load, held));
                    let facts: &Vec<(u32, bool)> = facts.get_or_insert_with(|| self.flow.facts(at, &root));
                    let against = |id: u32, is: bool| facts.iter().any(|&(f, holds)| holds != is && self.same(f, id, 0));
                    todo.extend(self.flow.reaching(var, self.at.peek(load), &against, held, &root)?);
                }
            }
        }
        found
    }

    /// Where the index `id` comes from.
    fn source(&self, mut id: u32, uboptr_reg: &Ids<Option<i16>>) -> Option<Source> {
        for _ in 0..16 {
            let (o, d) = self.of(id)?;
            match (o, d.len()) {
                (op::LOAD, 4..) if self.of(d[3]).is_some_and(|(o, v)| o == op::VARIABLE && v.len() >= 4 && v[3] == sc::FUNCTION) => {
                    return Some(Source::Variable(id, d[3]));
                }
                (op::BITCAST, 4) | (op::LOAD, 4..) => id = d[3],
                (op::EXT_INST, 7) if d[4] == GLSL_U_MIN || d[4] == GLSL_S_MIN => {
                    // the array's last element, against an index past its end
                    id = match (self.value(d[5]), self.value(d[6])) {
                        (Some(LAST), None) => d[6],
                        (None, Some(LAST)) => d[5],
                        _ => return None,
                    };
                }
                (op::BITWISE_AND, 5) => id = self.unmasked(d, |m| m == TEX_ID)?,
                (op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, 6) => {
                    let reg = uboptr_reg.peek(d[3])?;
                    return self.offset(d[5], reg).map(|off| Source::Handle(reg, off));
                }
                _ => return None,
            }
        }
        None
    }
}

/// What an image index was traced to: a handle at (register, byte offset), or a load (its id) of a function
/// variable.
enum Source {
    Handle(i16, u32),
    Variable(u32, u32),
}

/// `Ok(Some((module, sites)))`; `Ok(None)` when no access is resolved.
pub fn rewrite(w: &[u32], b: &Bindings, max_sites: usize) -> Result<Option<(Vec<u32>, Vec<Site>)>, String> {
    let Ok(m) = Module::open(w) else { return Ok(None) };
    if m.bound() == 0 || m.bound() > 0x3fffff || b.uboptr.is_empty() || b.noslot.is_empty() || max_sites == 0 {
        return Ok(None);
    }
    let mut sites = Vec::new();
    let r = run(&m, b, max_sites.min(MAX_SITES), &mut sites);
    m.done(r).map(|o| o.map(|o| (o, sites)))
}

fn run(m: &Module, b: &Bindings, max_sites: usize, sites: &mut Vec<Site>) -> Rewrite {
    let bound = m.bound();
    let mut dset = m.ids(None::<u32>)?;
    let mut dbind = m.ids(None::<u32>)?;
    let mut is_int32 = m.ids(false)?;
    let mut block = m.ids(false)?;
    let mut ptee = m.ids(0u32)?;
    // arrays of 16-byte elements, blocks whose first member is at 0, and blocks that are both
    let (mut vectors, mut at_start, mut plain) = (m.ids(false)?, m.ids(false)?, m.ids(false)?);
    let mut uboptr_reg = m.ids(None::<i16>)?;
    let mut noslot = m.ids(false)?;
    let mut defs = Defs { m, flow: Flow::default(), at: m.ids(0usize)?, constant: m.ids(None)?, fixed: m.ids(false)?, c0: 0, c1: (0, b.c1.1) };
    let (mut first_annot, mut first_fn) = (0, 0);
    let mut used = b.used;
    for x in m.insts(5) {
        let Ok(x) = x else { refuse!("malformed module") };
        let a = |k| m.at(x.i + k);
        if first_annot == 0
            && matches!(x.op, op::DECORATE | op::MEMBER_DECORATE | op::DECORATE_ID | op::DECORATE_STRING | op::MEMBER_DECORATE_STRING)
        {
            first_annot = x.i;
        }
        if first_fn == 0 && x.op == op::FUNCTION {
            first_fn = x.i;
        }
        match x.op {
            op::DECORATE if x.len >= 4 && a(1) < bound => {
                if a(2) == dec::DESCRIPTOR_SET {
                    dset.set(a(1), Some(a(3)));
                } else if a(2) == dec::BINDING {
                    dbind.set(a(1), Some(a(3)));
                } else if a(2) == dec::ARRAY_STRIDE && a(3) == 16 {
                    vectors.set(a(1), true);
                }
            }
            op::DECORATE if x.len == 3 && a(1) < bound && a(2) == dec::BLOCK => block.set(a(1), true),
            op::MEMBER_DECORATE if x.len >= 5 && a(1) < bound && a(2) == 0 && a(3) == dec::OFFSET => at_start.set(a(1), a(4) == 0),
            // a block that starts with an array of vectors
            op::TYPE_STRUCT if x.len >= 3 && a(1) < bound => plain.set(a(1), at_start.peek(a(1)) && vectors.peek(a(2))),
            op::TYPE_POINTER if x.len >= 4 && a(1) < bound => ptee.set(a(1), a(3)),
            op::TYPE_INT if x.len >= 4 && a(1) < bound && a(2) == 32 => is_int32.set(a(1), true),
            op::CONSTANT if x.len == 4 && a(1) < bound && a(2) < bound && is_int32.get(a(1)) => defs.constant.set(a(2), Some(a(3))),
            op::VARIABLE if first_fn != 0 && x.len >= 4 && a(2) < bound => defs.at.set(a(2), x.i),
            op::VARIABLE if x.len >= 4 && a(2) < bound => {
                let id = a(2);
                defs.fixed.set(id, a(3) == sc::INPUT || (a(3) == sc::UNIFORM && block.peek(ptee.peek(a(1)))));
                if let (Some(0), Some(binding)) = (dset.get(id), dbind.get(id)) {
                    if binding == b.c0 {
                        defs.c0 = id;
                    }
                    if binding == b.c1.0 && plain.peek(ptee.peek(a(1))) {
                        defs.c1.0 = id;
                    }
                    for (&at, &reg) in b.uboptr.iter().zip(b.uboptr_regs) {
                        if at == binding {
                            uboptr_reg.set(id, (reg >= 0).then_some(reg));
                        }
                    }
                    if a(3) == sc::UNIFORM_CONSTANT && b.noslot.iter().take(128).any(|&at| at == binding) {
                        noslot.set(id, true);
                    }
                }
            }
            op::LOAD
            | op::ACCESS_CHAIN
            | op::IN_BOUNDS_ACCESS_CHAIN
            | op::BITCAST
            | op::I_ADD
            | op::I_SUB
            | op::SELECT
            | op::LOGICAL_NOT
            | op::I_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL
            | op::SHIFT_RIGHT_LOGICAL
            | op::BITWISE_AND
            | op::EXT_INST
                if first_fn != 0 && x.len >= 3 && a(2) < bound =>
            {
                defs.at.set(a(2), x.i)
            }
            _ => {}
        }
    }
    if first_fn == 0 || first_annot == 0 || defs.c0 == 0 {
        return Ok(None);
    }
    defs.flow = Flow::of(m, first_fn)?;
    let into_array = |x: super::spv::Inst| is_access_chain(x.op) && x.len == 5 && noslot.peek(m.at(x.i + 3));
    // every use of the arrays in a function must be a one-index access chain
    let mut bad = m.ids(false)?;
    for x in m.insts(first_fn) {
        let x = x?;
        if into_array(x) {
            continue;
        }
        for k in 1..x.len {
            let id = m.at(x.i + k);
            if !(x.op == op::EXT_INST && k == 4) && noslot.peek(id) {
                bad.set(id, true);
            }
        }
    }
    // trace each chain's index to (register, offset)
    let mut found: Vec<(Site, u32, u32)> = Vec::new(); // (site, pointer type, array variable)
    let mut chain_site = m.ids(0u8)?; // 1 + site of a chain to rewrite
    for x in m.insts(first_fn) {
        let x = x?;
        if !into_array(x) || m.at(x.i + 2) >= bound {
            continue;
        }
        let (ptr_type, chain, var, index) = (m.at(x.i + 1), m.at(x.i + 2), m.at(x.i + 3), m.at(x.i + 4));
        if bad.get(var) {
            continue;
        }
        let Some((reg, off)) = defs.handle(index, x.i, &uboptr_reg) else {
            bad.set(var, true);
            continue;
        };
        let off = off as u16;
        let k = match found.iter().position(|(s, _, v)| *v == var && s.ubo_reg == reg && s.ubo_off == off) {
            Some(k) => k,
            None => {
                let orig = dbind.get(var).unwrap_or(u32::MAX);
                // the array's own binding serves its first site; the others take free ones
                let binding = if found.len() >= max_sites {
                    None
                } else if found.iter().any(|(s, _, _)| s.orig_bind == orig) {
                    (0..64u32).find(|&n| used >> n & 1 == 0).inspect(|&n| used |= 1 << n)
                } else {
                    Some(orig)
                };
                let Some(binding) = binding else {
                    bad.set(var, true);
                    continue;
                };
                found.push((Site { binding, orig_bind: orig, ubo_reg: reg, ubo_off: off, writes: 0 }, ptr_type, var));
                found.len() - 1
            }
        };
        chain_site.set(chain, k as u8 + 1);
    }
    // a use of a chain other than a load or a texel's pointer (a copy, a call) would outlive it: its array stays
    // as it is. A literal that equals its ID counts as one too.
    for x in m.insts(first_fn) {
        let x = x?;
        for k in 1..x.len {
            let ok = into_array(x) || k == 3 && matches!(x.op, op::LOAD | op::IMAGE_TEXEL_POINTER) || k == 4 && x.op == op::EXT_INST;
            let site = if ok { 0 } else { chain_site.peek(m.at(x.i + k)) };
            if site != 0 {
                bad.set(found[usize::from(site) - 1].2, true);
            }
        }
    }
    // an array with any chain left unresolved keeps all of them
    let mut dead = m.ids(false)?; // array variables that go
    let mut kept: Vec<(u32, u32)> = Vec::new(); // (pointer type, new variable)
    let mut remap = [0u8; MAX_SITES];
    for (k, &(site, ptr_type, var)) in found.iter().enumerate() {
        if bad.get(var) {
            continue;
        }
        dead.set(var, true);
        sites.push(site);
        kept.push((ptr_type, bound + kept.len() as u32));
        remap[k] = sites.len() as u8;
    }
    if sites.is_empty() {
        return Ok(None);
    }
    for id in 0..bound {
        let s = chain_site.get(id);
        if s != 0 {
            chain_site.set(id, remap[s as usize - 1]);
        }
    }
    // loads of the rewritten chains, and which of the images are written: by a store into a loaded one, or
    // by an atomic, which takes a texel pointer of the chain itself.
    let mut load_site = m.ids(0u8)?;
    for x in m.insts(first_fn) {
        let x = x?;
        let a = |k| m.at(x.i + k);
        match x.op {
            op::LOAD if x.len >= 4 && a(2) < bound && chain_site.peek(a(3)) != 0 => load_site.set(a(2), chain_site.get(a(3))),
            // the copy may be written: taken as a write
            op::COPY_OBJECT if x.len == 4 && load_site.peek(a(3)) != 0 => sites[load_site.get(a(3)) as usize - 1].writes = 1,
            op::IMAGE_TEXEL_POINTER if x.len >= 4 && chain_site.peek(a(3)) != 0 => sites[chain_site.get(a(3)) as usize - 1].writes = 1,
            op::IMAGE_WRITE if x.len >= 4 && load_site.peek(a(1)) != 0 => sites[load_site.get(a(1)) as usize - 1].writes = 1,
            _ => {}
        }
    }
    let gone = |id: u32| dead.peek(id) || chain_site.peek(id) != 0;
    let mut o = header(m);
    for x in m.insts(5) {
        let x = x?;
        let w = m.words(x);
        if x.op == op::ENTRY_POINT && m.version() >= 0x10400 {
            // only the interface ids after the name are dropped or added
            let mut k = 3;
            while k < x.len && w[k] & 0xff00_0000 != 0 {
                k += 1;
            }
            if k >= x.len {
                refuse!("entry point name not terminated");
            }
            let at = o.copy(&w[..k + 1]);
            o.extend(w[k + 1..].iter().filter(|&&id| !dead.peek(id)));
            o.extend(kept.iter().map(|&(_, v)| v));
            let len = o.len() - at;
            if len > 0xffff {
                refuse!("entry point too long");
            }
            o[at] = head(op::ENTRY_POINT, len);
            continue;
        }
        if x.i == first_annot {
            for (s, &(_, v)) in sites.iter().zip(&kept) {
                o.op(op::DECORATE, &[v, dec::DESCRIPTOR_SET, 0]);
                o.op(op::DECORATE, &[v, dec::BINDING, s.binding]);
            }
        }
        if x.i == first_fn {
            for &(ptr_type, v) in &kept {
                o.op(op::VARIABLE, &[ptr_type, v, sc::UNIFORM_CONSTANT]);
            }
        }
        let skip = match x.op {
            op::NAME => x.len >= 2 && gone(w[1]),
            op::DECORATE => x.len >= 3 && (gone(w[1]) || (w[2] == dec::NON_UNIFORM && load_site.peek(w[1]) != 0)),
            op::VARIABLE => x.len >= 4 && dead.peek(w[2]),
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => x.len == 5 && chain_site.peek(w[2]) != 0,
            _ => false,
        };
        if skip {
            continue;
        }
        let at = o.copy(w);
        if matches!(x.op, op::LOAD | op::IMAGE_TEXEL_POINTER) && x.len >= 4 && chain_site.peek(w[3]) != 0 {
            o[at + 3] = kept[chain_site.get(w[3]) as usize - 1].1;
        }
    }
    o[3] = bound + kept.len() as u32;
    Ok(Some(o))
}
