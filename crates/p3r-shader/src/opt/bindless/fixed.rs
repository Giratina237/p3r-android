//! Not in the C#: a handle loaded from a fixed place of a table in memory, in a register that held something else on another path.
//!
//! A compute shader loads the handles of its storage images through an address of `c[0]`. When it loads one only on the path that uses
//! it, the register merges that load with whatever it held before, and the C# removes the access: the particle sort lost 5 of its 32
//! writes that way. Nothing but the loaded word can be a handle there, so it is loaded again right before the access.

use super::table::phi_leaves;
use super::utils::{asg_operation, find_last_operation};
use super::{Pass, constant, is_pooled};
use crate::error::Result;
use crate::ir::{Ir, OpId, OperandId};
use crate::types::{Instruction, OperandType, StorageKind};

const MAX_DEPTH: u32 = 8;

/// Whether an operand is the same wherever the shader stands: made of constants and constant buffer words.
fn is_fixed(ir: &Ir, operand: OperandId, depth: u32) -> bool {
    if matches!(
        ir[operand].kind(),
        OperandType::Constant | OperandType::ConstantBuffer
    ) {
        return true;
    }
    depth < MAX_DEPTH
        && asg_operation(ir, operand).is_some_and(|op| {
            matches!(
                ir[op].inst(),
                Instruction::Add
                    | Instruction::Subtract
                    | Instruction::BitwiseAnd
                    | Instruction::BitwiseOr
                    | Instruction::ShiftLeft
                    | Instruction::ShiftRightU32
            ) && ir[op].storage_kind == StorageKind::None
                && ir[op].dests_count() == 1
                && all_sources(ir, op, |s| is_fixed(ir, s, depth + 1))
        })
}

fn all_sources(ir: &Ir, op: OpId, check: impl Fn(OperandId) -> bool) -> bool {
    (0..ir[op].sources_count()).all(|index| ir[op].get_source(index).is_some_and(&check))
}

/// The load behind a value, when it is one of a storage buffer's word at a fixed place.
fn fixed_load(ir: &Ir, operand: OperandId) -> Option<OpId> {
    asg_operation(ir, operand).filter(|&op| {
        ir[op].inst() == Instruction::Load
            && ir[op].storage_kind == StorageKind::StorageBuffer
            && ir[op].dests_count() == 1
            && all_sources(ir, op, |s| is_fixed(ir, s, 0))
    })
}

/// Whether two fixed values are made the same way.
fn is_same(ir: &Ir, a: OperandId, b: OperandId) -> bool {
    if a == b {
        return true;
    }
    match (asg_operation(ir, a), asg_operation(ir, b)) {
        (Some(x), Some(y)) => {
            ir[x].inst() == ir[y].inst()
                && ir[x].sources_count() == ir[y].sources_count()
                && (0..ir[x].sources_count()).all(|index| {
                    match (ir[x].get_source(index), ir[y].get_source(index)) {
                        (Some(p), Some(q)) => is_same(ir, p, q),
                        _ => false,
                    }
                })
        }
        (None, None) => ir[a].kind() == ir[b].kind() && ir[a].value() == ir[b].value(),
        _ => false,
    }
}

/// Whether a value was read from memory or an input, so it could be a handle of its own.
fn is_read(ir: &Ir, operand: OperandId) -> bool {
    asg_operation(ir, operand).is_some_and(|op| {
        matches!(ir[op].inst(), Instruction::Load | Instruction::Call)
            || ir[op].storage_kind != StorageKind::None
    })
}

impl Pass<'_, '_> {
    /// Gives the access its handle from the one fixed load among the values its register merges.
    pub(super) fn try_fixed_handle(&mut self, node: OpId) -> Result<bool> {
        let handle = self.ir[node].src(0)?;
        if !self.ir[handle]
            .asg_op
            .is_some_and(|op| self.ir[op].is_phi())
            || self.is_bindless_handle_allowed(handle)?
            // Read by whatever the register holds: nothing is lost.
            || is_pooled(self.ir, node)?
        {
            return Ok(false);
        }
        let ir = &*self.ir;
        let mut found: Option<OperandId> = None;
        let mut others_read = false;
        for leaf in phi_leaves(ir, handle)? {
            if fixed_load(ir, leaf).is_none() {
                others_read |= is_read(ir, leaf);
            } else if found.is_some_and(|f| !is_same(ir, f, leaf)) {
                return Ok(false);
            } else {
                found = Some(leaf);
            }
        }
        let Some(found) = found else {
            return Ok(false);
        };
        // Another value from memory is let pass only when the path to the access is the load's.
        if others_read {
            let last = find_last_operation(ir, handle, self.block, true)?;
            if fixed_load(ir, last).is_none() {
                return Ok(false);
            }
        }
        let again = self.load_again(node, found)?;
        self.ir.set_source(node, 0, Some(again))?;
        self.accessor
            .log("Bindless handle loaded again from its one fixed place.");
        Ok(true)
    }

    /// The operations that make a fixed value, once more before `node`.
    fn load_again(&mut self, node: OpId, operand: OperandId) -> Result<OperandId> {
        let Some(op) = asg_operation(self.ir, operand) else {
            return Ok(match constant(self.ir, operand) {
                Some(value) => self.ir.constant(value),
                None => operand,
            });
        };
        let (inst, kind) = (self.ir[op].inst(), self.ir[op].storage_kind);
        let mut sources = Vec::new();
        for index in 0..self.ir[op].sources_count() {
            let source = self.ir[op].src(index)?;
            sources.push(self.load_again(node, source)?);
        }
        let dest = self.ir.local();
        let copy = self.ir.new_op_storage(inst, kind, Some(dest), &sources);
        self.ir.add_before(node, copy);
        Ok(dest)
    }
}
