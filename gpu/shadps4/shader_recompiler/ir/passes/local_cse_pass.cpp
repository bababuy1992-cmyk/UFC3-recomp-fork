// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>

#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/microinstruction.h"
#include "shader_recompiler/ir/opcodes.h"
#include "shader_recompiler/ir/program.h"

namespace Shader::Optimization {
namespace {

bool IsCommutative(IR::Opcode op) noexcept {
    switch (op) {
    case IR::Opcode::IAdd32:
    case IR::Opcode::IMul32:
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::BitwiseXor32:
    case IR::Opcode::SMin32:
    case IR::Opcode::SMax32:
    case IR::Opcode::UMin32:
    case IR::Opcode::UMax32:
        return true;
    default:
        return false;
    }
}

bool IsPureCseOpcode(IR::Opcode op) noexcept {
    switch (op) {
    case IR::Opcode::IAdd32:
    case IR::Opcode::ISub32:
    case IR::Opcode::IMul32:
    case IR::Opcode::INeg32:
    case IR::Opcode::ShiftLeftLogical32:
    case IR::Opcode::ShiftRightLogical32:
    case IR::Opcode::ShiftRightArithmetic32:
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::BitwiseXor32:
    case IR::Opcode::BitwiseNot32:
    case IR::Opcode::BitFieldUExtract:
    case IR::Opcode::BitFieldSExtract:
    case IR::Opcode::BitFieldInsert32:
    case IR::Opcode::SMin32:
    case IR::Opcode::SMax32:
    case IR::Opcode::UMin32:
    case IR::Opcode::UMax32:
    case IR::Opcode::SelectU32:
    case IR::Opcode::SelectF32:
    case IR::Opcode::SelectU1:
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::BitCastF32U32:
    case IR::Opcode::ConvertF32U32:
    case IR::Opcode::ConvertF32S32:
    case IR::Opcode::FPNeg32:
    case IR::Opcode::FPAbs32:
    case IR::Opcode::FPAdd32:
    case IR::Opcode::FPSub32:
    case IR::Opcode::FPMul32:
    case IR::Opcode::FPDiv32:
    case IR::Opcode::FPFma32:
    case IR::Opcode::FPMin32:
    case IR::Opcode::FPMax32:
    case IR::Opcode::FPSaturate32:
    case IR::Opcode::FPClamp32:
    case IR::Opcode::FPRecip32:
    case IR::Opcode::FPRecipSqrt32:
    case IR::Opcode::FPSqrt:
    case IR::Opcode::FPExp2:
    case IR::Opcode::FPLog2:
    case IR::Opcode::CompositeExtractF32x2:
    case IR::Opcode::CompositeExtractF32x3:
    case IR::Opcode::CompositeExtractF32x4:
    case IR::Opcode::CompositeExtractU32x2:
    case IR::Opcode::CompositeExtractU32x3:
    case IR::Opcode::CompositeExtractU32x4:
    case IR::Opcode::CompositeConstructF32x2:
    case IR::Opcode::CompositeConstructF32x3:
    case IR::Opcode::CompositeConstructF32x4:
    case IR::Opcode::CompositeConstructU32x2:
    case IR::Opcode::CompositeConstructU32x3:
    case IR::Opcode::CompositeConstructU32x4:
        return true;
    default:
        return false;
    }
}

struct InstKey {
    IR::Opcode op{};
    u64 flags{};
    u8 num_args{};
    std::array<u64, 4> tags{};
    std::array<u64, 4> vals{};

    bool operator==(const InstKey& o) const noexcept {
        return op == o.op && flags == o.flags && num_args == o.num_args && tags == o.tags &&
               vals == o.vals;
    }
};

struct InstKeyHash {
    size_t operator()(const InstKey& k) const noexcept {
        u64 h = static_cast<u64>(k.op) * 0x9e3779b97f4a7c15ull ^
                (k.flags * 0x517cc1b727220a95ull) ^ k.num_args;
        for (u8 i = 0; i < k.num_args; ++i) {
            const u64 v = k.vals[i] ^ (k.tags[i] * 0x517cc1b727220a95ull);
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

bool EncodeValue(const IR::Value& v, u64& tag, u64& bits) noexcept {
    if (const IR::Inst* inst = v.TryInst()) {
        tag = 1u;
        bits = reinterpret_cast<uintptr_t>(inst);
        return true;
    }
    tag = 0x100u + static_cast<u64>(v.Type());
    bits = 0;
    switch (v.Type()) {
    case IR::Type::U1:
        bits = v.U1() ? 1u : 0u;
        return true;
    case IR::Type::U8:
        bits = v.U8();
        return true;
    case IR::Type::U16:
        bits = v.U16();
        return true;
    case IR::Type::U32:
        bits = v.U32();
        return true;
    case IR::Type::U64:
        bits = v.U64();
        return true;
    case IR::Type::F32: {
        const float f = v.F32();
        u32 u = 0;
        std::memcpy(&u, &f, sizeof(u));
        bits = u;
        return true;
    }
    case IR::Type::F64: {
        const double d = v.F64();
        std::memcpy(&bits, &d, sizeof(bits));
        return true;
    }
    case IR::Type::Attribute:
        bits = static_cast<u64>(v.Attribute());
        return true;
    case IR::Type::Patch:
        bits = static_cast<u64>(v.Patch());
        return true;
    case IR::Type::ScalarReg:
        bits = static_cast<u64>(v.ScalarReg());
        return true;
    case IR::Type::VectorReg:
        bits = static_cast<u64>(v.VectorReg());
        return true;
    case IR::Type::VirtualReg:
        bits = v.VirtualReg().Key();
        return true;
    default:
        // No vector/string immediates are used by the opcodes above; if one appears, do not
        // risk two different values sharing a key.
        return false;
    }
}

bool TryMakeKey(const IR::Inst& inst, InstKey& out) noexcept {
    const u32 n = static_cast<u32>(inst.NumArgs());
    if (n > 4) {
        return false;
    }
    out = InstKey{.op = inst.GetOpcode(),
                  .flags = inst.Flags<u64>(),
                  .num_args = static_cast<u8>(n)};
    for (u32 i = 0; i < n; ++i) {
        if (!EncodeValue(inst.Arg(i), out.tags[i], out.vals[i])) {
            return false;
        }
    }
    if (IsCommutative(out.op) && n == 2) {
        if (out.tags[1] < out.tags[0] ||
            (out.tags[1] == out.tags[0] && out.vals[1] < out.vals[0])) {
            std::swap(out.tags[0], out.tags[1]);
            std::swap(out.vals[0], out.vals[1]);
        }
    }
    return true;
}

bool IsU32Const(const IR::Value& v, u32 target) noexcept {
    return v.TryInst() == nullptr && v.Type() == IR::Type::U32 && v.U32() == target;
}

} // namespace

void LocalCsePass(IR::Program& program) {
    // BB_LOCAL_CSE=0 turns the pass off for bisecting a driver/shader regression.
    static const bool enabled = [] {
        const char* e = std::getenv("BB_LOCAL_CSE");
        return !(e && e[0] == '0');
    }();
    if (!enabled) {
        return;
    }
    std::unordered_map<InstKey, IR::Inst*, InstKeyHash> table;
    for (IR::Block* block : program.post_order_blocks) {
        table.clear();
        for (auto it = block->begin(); it != block->end();) {
            const auto cur = it;
            IR::Inst& inst = *it;
            ++it;
            const auto op = inst.GetOpcode();
            if (IR::IsPhi(inst) || !IsPureCseOpcode(op)) {
                continue;
            }
            // Bit-exact peephole identities.
            if (op == IR::Opcode::FPNeg32) {
                if (IR::Inst* inner = inst.Arg(0).TryInst();
                    inner && inner->GetOpcode() == IR::Opcode::FPNeg32) {
                    inst.ReplaceUsesWith(inner->Arg(0));
                    continue;
                }
            } else if (op == IR::Opcode::IAdd32) {
                if (IsU32Const(inst.Arg(0), 0)) {
                    inst.ReplaceUsesWith(inst.Arg(1));
                    continue;
                }
                if (IsU32Const(inst.Arg(1), 0)) {
                    inst.ReplaceUsesWith(inst.Arg(0));
                    continue;
                }
            } else if (op == IR::Opcode::ISub32) {
                if (IsU32Const(inst.Arg(1), 0)) {
                    inst.ReplaceUsesWith(inst.Arg(0));
                    continue;
                }
                if (inst.Arg(0) == inst.Arg(1)) {
                    IR::IREmitter ir{*block, cur};
                    inst.ReplaceUsesWith(ir.Imm32(0u));
                    continue;
                }
            } else if (op == IR::Opcode::IMul32) {
                if (IsU32Const(inst.Arg(0), 1)) {
                    inst.ReplaceUsesWith(inst.Arg(1));
                    continue;
                }
                if (IsU32Const(inst.Arg(1), 1)) {
                    inst.ReplaceUsesWith(inst.Arg(0));
                    continue;
                }
                if (IsU32Const(inst.Arg(0), 0) || IsU32Const(inst.Arg(1), 0)) {
                    IR::IREmitter ir{*block, cur};
                    inst.ReplaceUsesWith(ir.Imm32(0u));
                    continue;
                }
            } else if (op == IR::Opcode::ShiftLeftLogical32 ||
                       op == IR::Opcode::ShiftRightLogical32 ||
                       op == IR::Opcode::ShiftRightArithmetic32) {
                if (IsU32Const(inst.Arg(1), 0)) {
                    inst.ReplaceUsesWith(inst.Arg(0));
                    continue;
                }
            } else if (op == IR::Opcode::BitwiseOr32) {
                if (IsU32Const(inst.Arg(0), 0) || inst.Arg(0) == inst.Arg(1)) {
                    inst.ReplaceUsesWith(inst.Arg(1));
                    continue;
                }
                if (IsU32Const(inst.Arg(1), 0)) {
                    inst.ReplaceUsesWith(inst.Arg(0));
                    continue;
                }
            } else if (op == IR::Opcode::BitwiseAnd32) {
                if (IsU32Const(inst.Arg(0), ~0u) || inst.Arg(0) == inst.Arg(1)) {
                    inst.ReplaceUsesWith(inst.Arg(1));
                    continue;
                }
                if (IsU32Const(inst.Arg(1), ~0u)) {
                    inst.ReplaceUsesWith(inst.Arg(0));
                    continue;
                }
                if (IsU32Const(inst.Arg(0), 0) || IsU32Const(inst.Arg(1), 0)) {
                    IR::IREmitter ir{*block, cur};
                    inst.ReplaceUsesWith(ir.Imm32(0u));
                    continue;
                }
            } else if (op == IR::Opcode::BitwiseXor32) {
                if (IsU32Const(inst.Arg(0), 0)) {
                    inst.ReplaceUsesWith(inst.Arg(1));
                    continue;
                }
                if (IsU32Const(inst.Arg(1), 0)) {
                    inst.ReplaceUsesWith(inst.Arg(0));
                    continue;
                }
                if (inst.Arg(0) == inst.Arg(1)) {
                    IR::IREmitter ir{*block, cur};
                    inst.ReplaceUsesWith(ir.Imm32(0u));
                    continue;
                }
            } else if (op == IR::Opcode::SelectU32 || op == IR::Opcode::SelectF32 ||
                       op == IR::Opcode::SelectU1) {
                if (inst.Arg(1) == inst.Arg(2)) {
                    inst.ReplaceUsesWith(inst.Arg(1));
                    continue;
                }
            } else if (op == IR::Opcode::BitCastU32F32) {
                if (IR::Inst* inner = inst.Arg(0).TryInst();
                    inner && inner->GetOpcode() == IR::Opcode::BitCastF32U32) {
                    inst.ReplaceUsesWith(inner->Arg(0));
                    continue;
                }
            } else if (op == IR::Opcode::BitCastF32U32) {
                if (IR::Inst* inner = inst.Arg(0).TryInst();
                    inner && inner->GetOpcode() == IR::Opcode::BitCastU32F32) {
                    inst.ReplaceUsesWith(inner->Arg(0));
                    continue;
                }
            }

            InstKey key;
            if (!TryMakeKey(inst, key)) {
                continue;
            }
            const auto [found, inserted] = table.try_emplace(key, &inst);
            if (!inserted) {
                inst.ReplaceUsesWith(IR::Value{found->second});
            }
        }
    }
}

} // namespace Shader::Optimization
