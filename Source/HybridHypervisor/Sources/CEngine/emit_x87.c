// x87 Complete Extreme Fast Mode:
// Hot FP stack, arithmetic, rounding, compare, integer-convert, and control ops run
// directly in EL0 on shadow IEEE-754 double slots ctx->fp_d[0..7] tracked by the 8-bit
// bitmask ctx->fp_d_valid. Cache misses auto-populate fp_d[p] inline from (mm, fp_exp)
// without trapping to SVC_X87. Bit-exact 64-bit integer FILD/FISTP m64 memcpy preserves
// all 64 bits. Slow paths (SVC_X87, FXSAVE, HC_FALLBACK, HC_BOUNDARY) lazily flush fp_d[].
#include <stddef.h>
#include "tr_internal.h"
#include "tr_profile.h"

enum { NONE, LOAD16, LOAD32, LOAD64, LOAD80, AREA_READ, AREA_WRITE, STORE16, STORE32, STORE64, STORE80 };

static int mem_kind(int esc, int reg) {
    static const u8 table[8][8] = {
        {LOAD32, LOAD32, LOAD32, LOAD32, LOAD32, LOAD32, LOAD32, LOAD32}, // D8
        {LOAD32, NONE, STORE32, STORE32, AREA_READ, LOAD16, AREA_WRITE, STORE16}, // D9
        {LOAD32, LOAD32, LOAD32, LOAD32, LOAD32, LOAD32, LOAD32, LOAD32}, // DA
        {LOAD32, STORE32, STORE32, STORE32, NONE, LOAD80, NONE, STORE80}, // DB
        {LOAD64, LOAD64, LOAD64, LOAD64, LOAD64, LOAD64, LOAD64, LOAD64}, // DC
        {LOAD64, STORE64, STORE64, STORE64, AREA_READ, NONE, AREA_WRITE, STORE16}, // DD
        {LOAD16, LOAD16, LOAD16, LOAD16, LOAD16, LOAD16, LOAD16, LOAD16}, // DE
        {LOAD16, STORE16, STORE16, STORE16, LOAD80, LOAD64, STORE80, STORE64}, // DF
    };
    return table[esc][reg];
}

static void call_monitor_flags(const Insn *in, u32 flags) {
    svc(SVC_X87);
    E((u32)(in->sub == 8 ? 0xFFFF : in->sub << 8 | in->opc) | (u32)in->seg << 16 | (in->pfx == 0x66 ? 1u << 18 : 0) | flags);
    tr_aot_note_gva64_lit(tr_cc);
    E((u32)in->rip);
    E((u32)(in->rip >> 32));
}

static void call_monitor(const Insn *in) { call_monitor_flags(in, 0); }

typedef struct {
    u32 *p[64];
    u8 is_tbz[64];
    int n;
} SlowList;

static inline void add_cbz(SlowList *sl, int nz, int sf, int rt) {
    sl->p[sl->n] = tr_cc;
    sl->is_tbz[sl->n] = 0;
    sl->n++;
    cbz(nz, sf, rt, 0);
}

static inline void add_tbz(SlowList *sl, int nz, int rt, int bit) {
    sl->p[sl->n] = tr_cc;
    sl->is_tbz[sl->n] = 1;
    sl->n++;
    tbz(nz, rt, bit, 0);
}

static inline void patch_slow(const SlowList *sl) {
    for (int i = 0; i < sl->n; i++) {
        u32 off = (u32)(tr_cc - sl->p[i]);
        if (sl->is_tbz[i])
            *sl->p[i] |= (off & 0x3fffu) << 5;
        else
            *sl->p[i] |= (off & 0x7ffffu) << 5;
    }
}

static inline void patch_tbz_here(u32 *p) { *p |= ((u32)(tr_cc - p) & 0x3fffu) << 5; }
static inline void patch_b(u32 *p) { *p |= (u32)(tr_cc - p) & 0x3ffffffu; }
static inline void patch_cbz_here(u32 *p) { *p |= ((u32)(tr_cc - p) & 0x7ffffu) << 5; }

// All encodings verified against clang -arch arm64 + objdump.
static inline void fmov_d_x(int dd, int xn) { E(0x9E670000u | (u32)xn << 5 | (u32)dd); }
static inline void fmov_x_d(int xd, int dn) { E(0x9E660000u | (u32)dn << 5 | (u32)xd); }
static inline void fmov_s_w(int sd, int wn) { E(0x1E270000u | (u32)wn << 5 | (u32)sd); }
static inline void fmov_w_s(int wd, int sn) { E(0x1E260000u | (u32)sn << 5 | (u32)wd); }
static inline void fcvt_d_s(int dd, int sn) { E(0x1E22C000u | (u32)sn << 5 | (u32)dd); }
static inline void fcvt_s_d(int sd, int dn) { E(0x1E624000u | (u32)dn << 5 | (u32)sd); }
static inline void fadd_d(int dd, int dn, int dm) { E(0x1E602800u | (u32)dm << 16 | (u32)dn << 5 | (u32)dd); }
static inline void fsub_d(int dd, int dn, int dm) { E(0x1E603800u | (u32)dm << 16 | (u32)dn << 5 | (u32)dd); }
static inline void fmul_d(int dd, int dn, int dm) { E(0x1E600800u | (u32)dm << 16 | (u32)dn << 5 | (u32)dd); }
static inline void fdiv_d(int dd, int dn, int dm) { E(0x1E601800u | (u32)dm << 16 | (u32)dn << 5 | (u32)dd); }
static inline void fsqrt_d(int dd, int dn) { E(0x1E61C000u | (u32)dn << 5 | (u32)dd); }
static inline void fneg_d(int dd, int dn) { E(0x1E614000u | (u32)dn << 5 | (u32)dd); }
static inline void fmadd_d(int dd, int dn, int dm, int da) { E(0x1F400000u | (u32)dm << 16 | (u32)da << 10 | (u32)dn << 5 | (u32)dd); }
static inline void fmsub_d(int dd, int dn, int dm, int da) { E(0x1F408000u | (u32)dm << 16 | (u32)da << 10 | (u32)dn << 5 | (u32)dd); }
static inline void fcmp_d(int dn, int dm) { E(0x1E602000u | (u32)dm << 16 | (u32)dn << 5); }
static inline void scvtf_d_w(int dd, int wn) { E(0x1E620000u | (u32)wn << 5 | (u32)dd); }
static inline void frintn_d(int dd, int dn) { E(0x1E644000u | (u32)dn << 5 | (u32)dd); }
static inline void frintm_d(int dd, int dn) { E(0x1E654000u | (u32)dn << 5 | (u32)dd); }
static inline void frintp_d(int dd, int dn) { E(0x1E64C000u | (u32)dn << 5 | (u32)dd); }
static inline void frintz_d(int dd, int dn) { E(0x1E65C000u | (u32)dn << 5 | (u32)dd); }
static inline void fcvtns_w_d(int wd, int dn) { E(0x1E600000u | (u32)dn << 5 | (u32)wd); }
static inline void fcvtms_w_d(int wd, int dn) { E(0x1E700000u | (u32)dn << 5 | (u32)wd); }
static inline void fcvtps_w_d(int wd, int dn) { E(0x1E680000u | (u32)dn << 5 | (u32)wd); }
static inline void fcvtzs_w_d(int wd, int dn) { E(0x1E780000u | (u32)dn << 5 | (u32)wd); }
static inline void fcvtns_x_d(int xd, int dn) { E(0x9E600000u | (u32)dn << 5 | (u32)xd); }
static inline void fcvtms_x_d(int xd, int dn) { E(0x9E700000u | (u32)dn << 5 | (u32)xd); }
static inline void fcvtps_x_d(int xd, int dn) { E(0x9E680000u | (u32)dn << 5 | (u32)xd); }
static inline void fcvtzs_x_d(int xd, int dn) { E(0x9E780000u | (u32)dn << 5 | (u32)xd); }

// Guard: CR0.TS|EM == 0 and FSW.ES == 0. Loads S3 = *(u32*)&ctx->fp_top. Clobbers S1, S5.
static void emit_x87_guard(SlowList *sl) {
    ldst(1, 8, S1, (Addr){.base = CTX, .imm = offsetof(EngineCtx, cr0)});
    movimm(S5, 0xC);
    logic_reg(1, 0, 0, S1, S1, S5);
    add_cbz(sl, 1, 1, S1);
    ldst(1, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
    add_tbz(sl, 1, S3, 23); // FSW.ES
}

// Compute physical reg index p = (top + i) & 7 into `rd`, and verify tag bit is set (non-empty).
static void emit_st_phys_nonempty(int rd, int i, SlowList *sl) {
    if (i == 0) {
        ubfx(0, rd, S3, 0, 3);
    } else {
        add_imm(0, 0, 0, rd, S3, (u32)i);
        ubfx(0, rd, rd, 0, 3);
    }
    movimm(S1, 1);
    var_shift(0, 0, S1, S1, rd);
    lsl_imm(0, S1, S1, 8);
    logic_reg(0, 0, 0, S5, S3, S1);
    add_cbz(sl, 0, 0, S5); // empty -> slow
}

// Load physical slot `phys` into `dreg`.
// Fast path (fp_d_valid[phys] == 1): 1 LDR from fp_d[phys].
// Cold path: populate the shadow only when binary64 can represent the FP80
// value exactly. Keep the canonical slot intact for the software path otherwise.
// Preserves S3, phys (must not be S1/S2/S4/S5). Clobbers S1, S2, S4, S5.
static void emit_load_cached_d(int phys, int dreg, SlowList *sl) {
    ldst(1, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    movimm(S5, 1);
    var_shift(0, 0, S5, S5, phys);
    logic_reg(0, 0, 0, S2, S4, S5);
    u32 *miss = tr_cc;
    cbz(0, 0, S2, 0);

    // Hit: load fp_d[phys]
    add_reg(1, 0, 0, S1, CTX, phys, 3);
    ldst(1, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
    u32 *have_d = tr_cc;
    b_rel(0);

    // Miss: convert (mm[phys], fp_exp[phys]) -> IEEE-754 double inline & cache it!
    patch_cbz_here(miss);
    add_reg(1, 0, 0, S1, CTX, phys, 3);
    ldst(1, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, mm)});
    add_reg(1, 0, 0, S1, CTX, phys, 1);
    ldst(1, 2, S5, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_exp)});
    ubfx(0, S1, S5, 0, 15); // exp80
    u32 *is_zero = tr_cc;
    cbz(0, 0, S1, 0);

    add_tbz(sl, 0, S4, 63); // FP80 explicit integer bit
    ubfx(0, S2, S4, 0, 11);
    add_cbz(sl, 1, 0, S2); // significand would be narrowed
    movimm(S2, 15361);
    add_reg(0, 1, 0, S1, S1, S2, 0);
    lsr_imm(0, S2, S1, 11);
    add_cbz(sl, 1, 0, S2);
    add_imm(0, 0, 0, S2, S1, 2);
    add_tbz(sl, 1, S2, 11);

    add_imm(0, 0, 0, S1, S1, 1);
    ubfx(1, S4, S4, 11, 52);
    bfi(1, S4, S1, 52, 11);
    ubfx(1, S2, S5, 15, 1);
    bfi(1, S4, S2, 63, 1);
    u32 *cache_it = tr_cc;
    b_rel(0);

    patch_cbz_here(is_zero);
    add_cbz(sl, 1, 1, S4); // subnormal -> slow
    ubfx(1, S4, S5, 15, 1);
    lsl_imm(1, S4, S4, 63);

    patch_b(cache_it);
    add_reg(1, 0, 0, S1, CTX, phys, 3);
    ldst(0, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
    ldst(1, 8, S2, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    movimm(S5, 1);
    var_shift(0, 0, S5, S5, phys);
    logic_reg(0, 1, 0, S2, S2, S5);
    ldst(0, 8, S2, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});

    patch_b(have_d);
    fmov_d_x(dreg, S4);
}

// Store `dreg` into fp_d[phys] and set bit `phys` in fp_d_valid.
static void emit_store_cached_d(int dreg, int phys) {
    fmov_x_d(S4, dreg);
    add_reg(1, 0, 0, S1, CTX, phys, 3);
    ldst(0, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
    ldst(1, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    movimm(S5, 1);
    var_shift(0, 0, S5, S5, phys);
    logic_reg(0, 1, 0, S4, S4, S5);
    ldst(0, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
}

// Clear bit `phys` in fp_d_valid. Clobbers S4, S5.
static void emit_clear_cached_bit(int phys) {
    ldst(1, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    movimm(S5, 1);
    var_shift(0, 0, S5, S5, phys);
    logic_reg(0, 0, 1, S4, S4, S5); // BIC
    ldst(0, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
}

// Pop ST(0): clear tag bit + fp_d_valid bit for `p0` and advance fp_top = (p0 + 1) & 7 in S3.
static void emit_pop_st0(int p0) {
    emit_clear_cached_bit(p0);
    movimm(S1, 1);
    var_shift(0, 0, S1, S1, p0);
    lsl_imm(0, S1, S1, 8);
    logic_reg(0, 0, 1, S3, S3, S1);
    add_imm(0, 0, 0, S2, p0, 1);
    ubfx(0, S2, S2, 0, 3);
    bfi(0, S3, S2, 0, 3);
    ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
}

// S2 receives the new TOP and S1 the corresponding tag mask.
static void emit_prepare_push(SlowList *sl) {
    add_imm(0, 1, 0, S2, S3, 1);
    ubfx(0, S2, S2, 0, 3);
    movimm(S1, 1);
    var_shift(0, 0, S1, S1, S2);
    lsl_imm(0, S1, S1, 8);
    logic_reg(0, 0, 0, S5, S3, S1);
    add_cbz(sl, 1, 0, S5); // overflow -> slow
}

// Commit a push after its payload and shadow bit are ready.
static void emit_commit_push(void) {
    movimm(S4, (1u << 25) | 7);
    logic_reg(0, 0, 1, S3, S3, S4);
    logic_reg(0, 1, 0, S3, S3, S2);
    logic_reg(0, 1, 0, S3, S3, S1);
    ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
}

// Push raw IEEE-754 double bits in `val_reg` (not S1..S5) into fp_d[new_top].
static void emit_push_cached_x64(int val_reg, SlowList *sl) {
    emit_prepare_push(sl);
    add_reg(1, 0, 0, S5, CTX, S2, 3);
    ldst(0, 8, val_reg, (Addr){.base = S5, .imm = offsetof(EngineCtx, fp_d)});
    ldst(1, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    lsr_imm(0, S5, S1, 8);
    logic_reg(0, 1, 0, S4, S4, S5);
    ldst(0, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    emit_commit_push();
}

// Dispatch 4-way FCW.RC (bits 11:10) for FCVT*S (is64=false -> W_S4, is64=true -> X_S4) or FRINT* (mode=2 -> D_V_S0).
// Clobbers S1, S2, S4.
static void emit_fcw_round_dispatch(int mode) {
    ldst(1, 2, S1, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fcw)});
    ubfx(0, S1, S1, 10, 2); // RC: 0=N, 1=M, 2=P, 3=Z
    u32 *b_n = tr_cc; cbz(0, 0, S1, 0);
    add_imm(0, 1, 0, S2, S1, 1);
    u32 *b_m = tr_cc; cbz(0, 0, S2, 0);
    add_imm(0, 1, 0, S2, S1, 2);
    u32 *b_p = tr_cc; cbz(0, 0, S2, 0);
    // RC == 3 (Z)
    if (mode == 0) fcvtzs_w_d(S4, V_S0);
    else if (mode == 1) fcvtzs_x_d(S4, V_S0);
    else frintz_d(V_S0, V_S0);
    u32 *d3 = tr_cc; b_rel(0);

    patch_cbz_here(b_n);
    if (mode == 0) fcvtns_w_d(S4, V_S0);
    else if (mode == 1) fcvtns_x_d(S4, V_S0);
    else frintn_d(V_S0, V_S0);
    u32 *d0 = tr_cc; b_rel(0);

    patch_cbz_here(b_m);
    if (mode == 0) fcvtms_w_d(S4, V_S0);
    else if (mode == 1) fcvtms_x_d(S4, V_S0);
    else frintm_d(V_S0, V_S0);
    u32 *d1 = tr_cc; b_rel(0);

    patch_cbz_here(b_p);
    if (mode == 0) fcvtps_w_d(S4, V_S0);
    else if (mode == 1) fcvtps_x_d(S4, V_S0);
    else frintp_d(V_S0, V_S0);

    patch_b(d0);
    patch_b(d1);
    patch_b(d3);
}

// FLD m80 is a bitwise load, independent of the precision control.
static void load_m80_fast(const Insn *in, Addr a, Addr hi) {
    SlowList before_load = {0}, after_load = {0};
    emit_x87_guard(&before_load);
    ldst(1, 8, S0, a);
    ldst(1, 2, LR, hi);
    emit_prepare_push(&after_load);

    add_reg(1, 0, 0, S5, CTX, S2, 3);
    ldst(0, 8, S0, (Addr){.base = S5, .imm = offsetof(EngineCtx, mm)});
    add_reg(1, 0, 0, S5, CTX, S2, 1);
    ldst(0, 2, LR, (Addr){.base = S5, .imm = offsetof(EngineCtx, fp_exp)});
    emit_clear_cached_bit(S2);
    emit_commit_push();
    u32 *done = tr_cc;
    b_rel(0);

    patch_slow(&after_load);
    mov_reg(0, S1, LR);
    patch_slow(&before_load);
    call_monitor_flags(in, X87_REQUIRE_MASKED);
    patch_b(done);
}

// Fast EL0 FSTP m80 (DB /7)
static void store_m80_fast(const Insn *in, Addr a, Addr hi) {
    SlowList sl = {.n = 0};
    emit_x87_guard(&sl);
    emit_st_phys_nonempty(S0, 0, &sl);
    ldst(1, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    var_shift(0, 1, S4, S4, S0);
    add_reg(1, 0, 0, S1, CTX, S0, 3);
    u32 *raw = tr_cc;
    tbz(0, S4, 0, 0);
    ldst(1, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
    ubfx(1, S1, S4, 52, 11);
    u32 *is_zero = tr_cc;
    cbz(0, 0, S1, 0);

    add_imm(0, 0, 0, S2, S1, 1);
    add_tbz(&sl, 1, S2, 11);

    movimm(S2, 15360);
    add_reg(0, 0, 0, S5, S1, S2, 0);
    ubfx(1, S2, S4, 63, 1);
    bfi(0, S5, S2, 15, 1);
    lsl_imm(1, S4, S4, 11);
    movimm(S2, 1ULL << 63);
    logic_reg(1, 1, 0, S4, S4, S2);
    u32 *do_store = tr_cc;
    b_rel(0);

    patch_cbz_here(is_zero);
    ubfx(1, S2, S4, 0, 52);
    add_cbz(&sl, 1, 1, S2);
    ubfx(1, S5, S4, 63, 1);
    lsl_imm(0, S5, S5, 15);
    movimm(S4, 0);

    u32 *zero_store = tr_cc;
    b_rel(0);
    patch_tbz_here(raw);
    add_reg(1, 0, 0, S1, CTX, S0, 1);
    ldst(1, 2, S5, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_exp)});
    add_reg(1, 0, 0, S1, CTX, S0, 3);
    ldst(1, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, mm)});
    patch_b(do_store);
    patch_b(zero_store);
    ldst(0, 8, S4, a);
    ldst(0, 2, S5, hi);
    movimm(S4, 1u << 25); // C1
    logic_reg(0, 0, 1, S3, S3, S4);
    emit_pop_st0(S0);
    u32 *done = tr_cc;
    b_rel(0);

    patch_slow(&sl);
    call_monitor_flags(in, X87_REQUIRE_MASKED);
    ldst(0, 8, S0, a);
    ldst(0, 2, S1, hi);
    ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
    patch_b(done);
}

// Fast EL0 FLDCW (D9 /5) & FNSTCW (D9 /7)
static void fcw_fast(const Insn *in, Addr a, bool is_store) {
    SlowList sl = {.n = 0};
    ldst(1, 8, S1, (Addr){.base = CTX, .imm = offsetof(EngineCtx, cr0)});
    movimm(S5, 0xC);
    logic_reg(1, 0, 0, S1, S1, S5);
    add_cbz(&sl, 1, 1, S1);
    if (is_store) {
        ldst(1, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fcw)});
        ldst(0, 2, S0, a);
    } else {
        ldst(1, 2, S1, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fsw)});
        logic_reg(0, 0, 1, S1, S1, S0);
        movimm(S2, 0x3F);
        logic_reg(0, 0, 0, S1, S1, S2);
        add_cbz(&sl, 1, 0, S1);
        ldst(0, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fcw)});
    }
    u32 *done = tr_cc;
    b_rel(0);

    patch_slow(&sl);
    call_monitor(in);
    if (is_store) {
        ldst(0, 2, S0, a);
        ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
    }
    patch_b(done);
}

// Fast FLD m32 (D9 /0) / FLD m64 (DD /0)
static void load_fast_fp(const Insn *in, bool is32) {
    SlowList sl = {.n = 0};
    emit_x87_guard(&sl);
    if (is32) {
        fmov_s_w(V_S0, S0);
        fcvt_d_s(V_S0, V_S0);
        fmov_x_d(S0, V_S0);
    }
    emit_push_cached_x64(S0, &sl);
    u32 *done = tr_cc;
    b_rel(0);

    patch_slow(&sl);
    if (is32)
        ldst(1, 4, S0, (Addr){.base = AD});
    call_monitor(in);
    patch_b(done);
}

// Fast FST/FSTP m64 (DD /2, /3) or m32 (D9 /2, /3)
static void store_fast_fp(const Insn *in, Addr a, bool is32, bool pop) {
    SlowList sl = {.n = 0};
    emit_x87_guard(&sl);
    emit_st_phys_nonempty(S0, 0, &sl);
    emit_load_cached_d(S0, V_S0, &sl);
    if (is32) {
        fcvt_s_d(V_S0, V_S0);
        fmov_w_s(S4, V_S0);
        ldst(0, 4, S4, a);
    } else {
        fmov_x_d(S4, V_S0);
        ldst(0, 8, S4, a);
    }
    if (pop)
        emit_pop_st0(S0);
    u32 *done = tr_cc;
    b_rel(0);

    patch_slow(&sl);
    call_monitor(in);
    ldst(0, is32 ? 4 : 8, S0, a);
    ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
    patch_b(done);
}

// Update x87 FSW C3/C2/C0 from ARM64 FCMP V_S0, V_S1 without clobbering x86 NZCV.
static void emit_fcom_body(int p0, bool pop) {
    mrs_nzcv(S4);
    fcmp_d(V_S0, V_S1);
    movimm(S2, 0);
    movimm(S1, 0x40000000u); // C3 (EQ)
    csel(0, S2, S1, S2, 0);
    movimm(S1, 0x01000000u); // C0 (LT: N==1)
    csel(0, S2, S1, S2, 4);
    movimm(S1, 0x45000000u); // C3|C2|C0 (VS: unordered)
    csel(0, S2, S1, S2, 6);
    msr_nzcv(S4);
    movimm(S1, 0x47000000u);
    logic_reg(0, 0, 1, S3, S3, S1);
    logic_reg(0, 1, 0, S3, S3, S2);
    if (pop)
        emit_pop_st0(p0);
    else
        ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
}

// Fast DC m64, D8 m32, DA int32, DE int16 arithmetic & compare. S0 holds loaded mem value.
// kind_mode: 0=m64, 1=m32, 2=int32, 3=int16
static void arith_mem_fast(const Insn *in, int reg, int kind_mode) {
    SlowList sl = {.n = 0};
    emit_x87_guard(&sl);
    if (kind_mode == 0) {
        fmov_d_x(V_S1, S0);
    } else if (kind_mode == 1) {
        fmov_s_w(V_S1, S0);
        fcvt_d_s(V_S1, V_S1);
    } else {
        if (kind_mode == 3)
            sbfx(0, S0, S0, 0, 16);
        scvtf_d_w(V_S1, S0);
    }
    emit_st_phys_nonempty(S0, 0, &sl);
    emit_load_cached_d(S0, V_S0, &sl);
    if (reg == 2 || reg == 3) {
        emit_fcom_body(S0, reg == 3);
    } else {
        switch (reg) {
            case 0: fadd_d(V_S0, V_S0, V_S1); break;
            case 1: fmul_d(V_S0, V_S0, V_S1); break;
            case 4: fsub_d(V_S0, V_S0, V_S1); break;
            case 5: fsub_d(V_S0, V_S1, V_S0); break;
            case 6: fdiv_d(V_S0, V_S0, V_S1); break;
            case 7: fdiv_d(V_S0, V_S1, V_S0); break;
        }
        emit_store_cached_d(V_S0, S0);
    }
    u32 *done = tr_cc;
    b_rel(0);

    patch_slow(&sl);
    ldst(1, kind_mode == 0 ? 8 : kind_mode == 3 ? 2 : 4, S0, (Addr){.base = AD});
    call_monitor(in);
    patch_b(done);
}

// Lossless EL0 FILD m16 (DF /0) and FILD m32 (DB /0)
static void fild_int32_fast(const Insn *in, bool is16) {
    SlowList sl = {.n = 0};
    emit_x87_guard(&sl);
    if (is16)
        sbfx(0, S0, S0, 0, 16);
    scvtf_d_w(V_S0, S0);
    fmov_x_d(S0, V_S0);
    emit_push_cached_x64(S0, &sl);
    u32 *done = tr_cc;
    b_rel(0);

    patch_slow(&sl);
    ldst(1, is16 ? 2 : 4, S0, (Addr){.base = AD});
    call_monitor(in);
    patch_b(done);
}

// Fast EL0 FIST/FISTP m16 (DF /2,/3) and m32 (DB /2,/3) honoring all 4 FCW.RC modes!
static void fist_int_fast(const Insn *in, Addr a, bool is16, bool pop) {
    SlowList sl = {.n = 0};
    emit_x87_guard(&sl);
    emit_st_phys_nonempty(S0, 0, &sl);
    emit_load_cached_d(S0, V_S0, &sl);
    // Reject NaN/Inf or |x| >= 2^(15 or 31) (exp64 >= 1023 + 14/30 conservative safe bound) -> slow
    fmov_x_d(S4, V_S0);
    ubfx(1, S1, S4, 52, 11);
    movimm(S2, is16 ? 1037 : 1053); // |x| < 2^14 or 2^30: guaranteed no int16/int32 overflow under any RC
    add_reg(0, 1, 0, S1, S1, S2, 0);
    add_tbz(&sl, 0, S1, 31);
    emit_fcw_round_dispatch(0); // W_S4 = rounded int32
    ldst(0, is16 ? 2 : 4, S4, a);
    if (pop)
        emit_pop_st0(S0);
    u32 *done = tr_cc;
    b_rel(0);

    patch_slow(&sl);
    call_monitor(in);
    ldst(0, is16 ? 2 : 4, S0, a);
    ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
    patch_b(done);
}

// Bit-exact EL0 FILD m64 (DF /5)
static void fild_m64_fast(const Insn *in) {
    SlowList sl = {.n = 0};
    emit_x87_guard(&sl);
    add_imm(0, 1, 0, S2, S3, 1);
    ubfx(0, S2, S2, 0, 3);
    movimm(S1, 1);
    var_shift(0, 0, S1, S1, S2);
    lsl_imm(0, S1, S1, 8);
    logic_reg(0, 0, 0, S5, S3, S1);
    add_cbz(&sl, 1, 0, S5);

    u32 *is_zero = tr_cc;
    cbz(0, 1, S0, 0);

    asr_imm(1, S4, S0, 63);
    logic_reg(1, 2, 0, S5, S0, S4);
    add_reg(1, 1, 0, S5, S5, S4, 0);
    clz(1, S4, S5);
    var_shift(1, 0, S5, S5, S4);
    movimm(AD, 16446);
    add_reg(0, 1, 0, S4, AD, S4, 0);
    ubfx(1, AD, S0, 63, 1);
    bfi(0, S4, AD, 15, 1);
    u32 *do_store = tr_cc;
    b_rel(0);

    patch_cbz_here(is_zero);
    movimm(S5, 0);
    movimm(S4, 0);

    patch_b(do_store);
    add_reg(1, 0, 0, AD, CTX, S2, 3);
    ldst(0, 8, S5, (Addr){.base = AD, .imm = offsetof(EngineCtx, mm)});
    add_reg(1, 0, 0, AD, CTX, S2, 1);
    ldst(0, 2, S4, (Addr){.base = AD, .imm = offsetof(EngineCtx, fp_exp)});
    emit_clear_cached_bit(S2);
    movimm(S0, (1u << 25) | 7);
    logic_reg(0, 0, 1, S3, S3, S0);
    logic_reg(0, 1, 0, S3, S3, S2);
    logic_reg(0, 1, 0, S3, S3, S1);
    ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
    u32 *done = tr_cc;
    b_rel(0);

    patch_slow(&sl);
    call_monitor(in);
    patch_b(done);
}

// Dual-path EL0 FISTP m64 (DF /7): cached double (all 4 FCW.RC) + exact 64-bit integer memcpy.
static void fistp_m64_fast(const Insn *in, Addr a) {
    SlowList sl = {.n = 0};
    emit_x87_guard(&sl);
    emit_st_phys_nonempty(S0, 0, &sl);
    ldst(1, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    movimm(S5, 1);
    var_shift(0, 0, S5, S5, S0);
    logic_reg(0, 0, 0, S5, S4, S5);
    u32 *is_exact80 = tr_cc;
    cbz(0, 0, S5, 0);

    // Cached double path: require |x| < 2^62 (exp64 < 1085) -> guaranteed no int64 overflow
    add_reg(1, 0, 0, S1, CTX, S0, 3);
    ldst(1, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
    ubfx(1, S1, S4, 52, 11);
    movimm(S2, 1085);
    add_reg(0, 1, 0, S1, S1, S2, 0);
    add_tbz(&sl, 0, S1, 31);
    fmov_d_x(V_S0, S4);
    emit_fcw_round_dispatch(1); // X_S4 = rounded int64
    ldst(0, 8, S4, a);
    emit_pop_st0(S0);
    u32 *done_d = tr_cc;
    b_rel(0);

    patch_cbz_here(is_exact80);
    add_reg(1, 0, 0, S1, CTX, S0, 3);
    ldst(1, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, mm)});
    add_reg(1, 0, 0, S1, CTX, S0, 1);
    ldst(1, 2, S5, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_exp)});

    ubfx(0, S1, S5, 0, 15);
    u32 *is_zero = tr_cc;
    cbz(0, 0, S1, 0);

    movimm(S2, 16383);
    add_reg(0, 1, 0, S1, S1, S2, 0);
    lsr_imm(0, S2, S1, 6);
    add_cbz(&sl, 1, 0, S2);
    add_imm(0, 0, 0, S2, S1, 1);
    add_tbz(&sl, 1, S2, 6);

    movimm(S2, 63);
    add_reg(0, 1, 0, S2, S2, S1, 0);
    add_imm(0, 0, 0, S1, S1, 1);
    var_shift(1, 0, S1, S4, S1);
    add_cbz(&sl, 1, 1, S1);

    var_shift(1, 1, S4, S4, S2);
    u32 *pos = tr_cc;
    tbz(0, S5, 15, 0);
    add_reg(1, 1, 0, S4, XZR, S4, 0);
    u32 *do_store = tr_cc;
    b_rel(0);

    patch_cbz_here(is_zero);
    add_cbz(&sl, 1, 1, S4);
    movimm(S4, 0);

    patch_b(do_store);
    *pos |= ((u32)(tr_cc - pos) & 0x3fffu) << 5;
    ldst(0, 8, S4, a);
    emit_pop_st0(S0);
    u32 *done = tr_cc;
    b_rel(0);

    patch_slow(&sl);
    call_monitor(in);
    ldst(0, 8, S0, a);
    ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
    patch_b(done);
    patch_b(done_d);
}

// Fast register-register x87 ops.
static bool try_fast_reg(const Insn *in) {
    int esc = in->sub, m = in->opc, reg = (m >> 3) & 7, rm = m & 7;

    // FWAIT (9B)
    if (esc == 8) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // DF E0: FNSTSW AX
    if (esc == 7 && m == 0xE0) {
        SlowList sl = {.n = 0};
        ldst(1, 8, S1, (Addr){.base = CTX, .imm = offsetof(EngineCtx, cr0)});
        movimm(S5, 0xC);
        logic_reg(1, 0, 0, S1, S1, S5);
        add_cbz(&sl, 1, 1, S1);
        ldst(1, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
        lsr_imm(0, S0, S3, 16);
        ubfx(0, S1, S3, 0, 3);
        bfi(0, S0, S1, 11, 3);
        gpr_write(0, 2, false, S0);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        gpr_write(0, 2, false, S0);
        patch_b(done);
        return true;
    }

    // D9 D0: FNOP
    if (esc == 1 && m == 0xD0) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 E8..EE: FLD1, FLDL2T, FLDL2E, FLDPI, FLDLG2, FLDLN2, FLDZ
    if (esc == 1 && m >= 0xE8 && m <= 0xEE) {
        static const u64 kconsts[7] = {
            0x3FF0000000000000ULL, // 1.0
            0x400A934F0979A371ULL, // log2(10)
            0x3FF71547652B82FEULL, // log2(e)
            0x400921FB54442D18ULL, // pi
            0x3FD34413509F79FFULL, // log10(2)
            0x3FE62E42FEFA39EFULL, // ln(2)
            0x0000000000000000ULL, // 0.0
        };
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        movimm(S0, kconsts[m - 0xE8]);
        emit_push_cached_x64(S0, &sl);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 E4: FTST (compare ST(0) with +0.0)
    if (esc == 1 && m == 0xE4) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        fmov_d_x(V_S1, XZR);
        emit_fcom_body(S0, false);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 E5: FXAM (fast path for normal finite numbers & zero; rare subnormal/Inf/NaN/empty -> monitor)
    if (esc == 1 && m == 0xE5) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        fmov_x_d(S4, V_S0);
        ubfx(1, S1, S4, 52, 11);
        movimm(S5, 0x7FF);
        add_reg(1, 1, 1, XZR, S1, S5, 0);
        cset(S2, 0); // EQ: Inf or NaN -> slow
        add_cbz(&sl, 1, 0, S2);
        // Check if exp == 0 (zero or subnormal)
        u32 *b_exp_nz = tr_cc;
        cbz(1, 1, S1, 0);
        // exp == 0: if mantissa != 0 (subnormal), slow; else zero (FC3 = 0x4000)
        ubfx(1, S2, S4, 0, 52);
        add_cbz(&sl, 1, 1, S2);
        movimm(S1, 0x4000u << 16); // FC3
        u32 *b_have_cc = tr_cc;
        b_rel(0);
        patch_cbz_here(b_exp_nz);
        movimm(S1, 0x0400u << 16); // FC2 (normal)
        patch_b(b_have_cc);
        // Add FC1 (0x0200 << 16 = bit 25) if sign bit 63 is set
        lsr_imm(1, S2, S4, 63);
        lsl_imm(0, S2, S2, 25);
        logic_reg(0, 1, 0, S1, S1, S2);
        movimm(S5, 0x4700u << 16);
        logic_reg(0, 0, 1, S3, S3, S5);
        logic_reg(0, 1, 0, S3, S3, S1);
        ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 F6 (FDECSTP) / D9 F7 (FINCSTP)
    if (esc == 1 && (m == 0xF6 || m == 0xF7)) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        add_imm(0, 0, 0, S1, S3, m == 0xF7 ? 1u : 7u);
        ubfx(0, S1, S1, 0, 3);
        bfi(0, S3, S1, 0, 3);
        ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 F5 (FPREM1) / D9 F8 (FPREM)
    if (esc == 1 && (m == 0xF5 || m == 0xF8)) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_st_phys_nonempty(AD, 1, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        emit_load_cached_d(AD, V_S1, &sl);
        fdiv_d(V_S2, V_S0, V_S1);
        fmov_x_d(S1, V_S2);
        ubfx(1, S2, S1, 52, 11);
        movimm(S5, 1073); // |q| < 2^50 (also rejects NaN/Inf from b==0 or a==Inf)
        add_reg(1, 1, 1, XZR, S2, S5, 0);
        cset(S1, 2); // CS: >= 1073 -> slow
        add_cbz(&sl, 1, 0, S1);
        if (m == 0xF5)
            frintn_d(V_S2, V_S2);
        else
            frintz_d(V_S2, V_S2);
        fcvtzs_x_d(S4, V_S2);
        fmsub_d(V_S0, V_S2, V_S1, V_S0); // V_S0 = a - q * b
        emit_store_cached_d(V_S0, S0);
        // x87 FPREM sets C0,C3,C1 = bits 2,1,0 of |q|, and C2 = 0
        add_reg(1, 1, 1, XZR, S4, XZR, 0);
        add_reg(1, 1, 0, S1, XZR, S4, 0);
        csel(1, S4, S1, S4, 11); // LT -> -S4
        movimm(S5, 0x4700u << 16);
        logic_reg(0, 0, 1, S3, S3, S5);
        // bit 0 -> C1 (bit 25), bit 1 -> C3 (bit 30), bit 2 -> C0 (bit 24)
        ubfx(0, S1, S4, 0, 1);
        bfi(0, S3, S1, 25, 1);
        ubfx(0, S1, S4, 1, 1);
        bfi(0, S3, S1, 30, 1);
        ubfx(0, S1, S4, 2, 1);
        bfi(0, S3, S1, 24, 1);
        ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 FD: FSCALE (ST(0) *= 2^trunc(ST(1)))
    if (esc == 1 && m == 0xFD) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_st_phys_nonempty(AD, 1, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        emit_load_cached_d(AD, V_S1, &sl);
        fmov_x_d(S4, V_S0);
        ubfx(1, S1, S4, 52, 11); // exp_a
        add_cbz(&sl, 0, 0, S1);  // exp_a == 0 (zero/subnormal) -> slow
        movimm(S5, 0x7FF);
        add_reg(1, 1, 1, XZR, S1, S5, 0);
        cset(S2, 0);
        add_cbz(&sl, 1, 0, S2);  // Inf/NaN -> slow
        fmov_x_d(S2, V_S1);
        ubfx(1, S2, S2, 52, 11); // exp_b
        movimm(S5, 1032);        // |b| < 512
        add_reg(1, 1, 1, XZR, S2, S5, 0);
        cset(S2, 2);
        add_cbz(&sl, 1, 0, S2);
        fcvtzs_w_d(S2, V_S1);
        sbfx(1, S2, S2, 0, 32);
        add_reg(1, 0, 0, S1, S1, S2, 0); // new_exp = exp_a + trunc(b)
        add_imm(1, 1, 1, S2, S1, 1);     // (new_exp - 1) <u 2046
        movimm(S5, 2046);
        add_reg(1, 1, 1, XZR, S2, S5, 0);
        cset(S2, 2); // CS: out of normal double exponent range -> slow
        add_cbz(&sl, 1, 0, S2);
        bfi(1, S4, S1, 52, 11);
        add_reg(1, 0, 0, S1, CTX, S0, 3);
        ldst(0, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 F2: FPTAN (fast EL0 double tan(x) for |x| < 1024, replaces ST(0) with tan(x), pushes 1.0, clears C2)
    if (esc == 1 && m == 0xF2) {
        static const u64 ktan_c[12] = {
            0x3FD5555555555555ULL, // 1/3
            0x3FC1111111111111ULL, // 2/15
            0x3FABA1BA1BA1BA1CULL, // 17/315
            0x3F9664F4882C10FAULL, // 62/2835
            0x3F8226E355E6C23DULL, // 1382/155925
            0x3F6D6D3D0E157DE0ULL, // 21844/6081075
            0x3F57DA36452B75E3ULL, // 929569/638512875
            0x3F43558248036744ULL, // 6404582/10854718875
            0x3F2F57D7734D1664ULL, // 443861162/1856156927625
            0x3F1967E18AFCAFADULL, // 18888466084/194896477400625
            0x3F0497D8EEA25259ULL, // 113927491862/2900518163668125
            0x3EEF1E3B2B1B7C50ULL, // 58870668456604/3698160658676859375
        };
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        // Check stack not full (ST(7) must be empty before modifying ST(0) and pushing 1.0)
        add_imm(0, 0, 0, S1, S3, 7);
        ubfx(0, S1, S1, 0, 3);
        lsr_imm(0, S2, S3, 8);
        var_shift(0, 1, S2, S2, S1);
        add_tbz(&sl, 1, S2, 0); // stack overflow -> slow
        emit_load_cached_d(S0, V_S0, &sl);
        fmov_x_d(S1, V_S0);
        ubfx(1, S2, S1, 0, 63); // |x| bits
        movimm(S5, 0x4090000000000000ULL); // 1024.0
        add_reg(1, 1, 1, XZR, S2, S5, 0);
        cset(S1, 2); // CS: >= 1024.0 or NaN/Inf -> slow
        add_cbz(&sl, 1, 0, S1);
        // Cody-Waite range reduction: k = round(x * (2/pi)), r = (x - k*PIO2_HI) - k*PIO2_LO
        movimm(S1, 0x3FE45F306DC9C883ULL); // 2/pi
        fmov_d_x(28, S1);
        fmul_d(V_S1, V_S0, 28);
        frintn_d(V_S1, V_S1);
        fcvtzs_w_d(S4, V_S1); // int32 k in S4
        movimm(S1, 0x3FF921FB54400000ULL); // PIO2_HI
        fmov_d_x(28, S1);
        fmsub_d(V_S0, V_S1, 28, V_S0);
        movimm(S1, 0x3DD0B4611A626331ULL); // PIO2_LO
        fmov_d_x(28, S1);
        fmsub_d(V_S0, V_S1, 28, V_S0);
        // u = r * 0.5, z = u * u, uz = u * z
        movimm(S1, 0x3FE0000000000000ULL); // 0.5
        fmov_d_x(28, S1);
        fmul_d(V_S0, V_S0, 28); // V_S0 = u
        fmul_d(V_S1, V_S0, V_S0); // V_S1 = z = u^2
        fmul_d(27, V_S0, V_S1);   // v27 = u * z
        movimm(S1, ktan_c[11]);
        fmov_d_x(V_S2, S1);
        for (int ci = 10; ci >= 0; ci--) {
            movimm(S1, ktan_c[ci]);
            fmov_d_x(28, S1);
            fmadd_d(V_S2, V_S2, V_S1, 28);
        }
        fmadd_d(V_S0, 27, V_S2, V_S0); // V_S0 = tu = u + (u*z)*p
        // res = (tu + tu) / (1.0 - tu * tu)
        fadd_d(27, V_S0, V_S0);
        movimm(S1, 0x3FF0000000000000ULL); // 1.0
        fmov_d_x(28, S1);
        fmsub_d(V_S1, V_S0, V_S0, 28);
        fdiv_d(V_S0, 27, V_S1);
        // If k & 1: res = -1.0 / res
        u32 *b_even = tr_cc;
        tbz(0, S4, 0, 0);
        movimm(S1, 0xBFF0000000000000ULL); // -1.0
        fmov_d_x(28, S1);
        fdiv_d(V_S0, 28, V_S0);
        *b_even |= ((u32)(tr_cc - b_even) & 0x3fffu) << 5;
        // Store tan(x) in ST(0), clear C2 (bit 26), push 1.0
        emit_store_cached_d(V_S0, S0);
        movimm(S1, 1u << 26);
        logic_reg(0, 0, 1, S3, S3, S1);
        movimm(S0, 0x3FF0000000000000ULL);
        emit_push_cached_x64(S0, &sl);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 F0: F2XM1 (2^ST(0) - 1, |ST(0)| <= 1.0) in extreme fast double mode
    if (esc == 1 && m == 0xF0) {
        static const u64 kexp_c[14] = {
            0x3FE0000000000000ULL, 0x3FC5555555555555ULL, 0x3FA5555555555555ULL, 0x3F81111111111111ULL,
            0x3F56C16C16C16C17ULL, 0x3F2A01A01A01A01AULL, 0x3EFA01A01A01A01AULL, 0x3EC71DE3A556C734ULL,
            0x3E927E4FB7789F5CULL, 0x3E5AE64567F544E4ULL, 0x3E21EED8EFF8D898ULL, 0x3DE6124613A86D09ULL,
            0x3DA93974A8C07C9DULL, 0x3D6AE7F3E733B81FULL,
        };
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        fmov_x_d(S1, V_S0);
        ubfx(1, S2, S1, 0, 63); // |x| bits
        movimm(S5, 0x3FF0000000000000ULL); // 1.0
        add_reg(1, 1, 1, XZR, S5, S2, 0);
        cset(S1, 3); // CC: |x| > 1.0 or NaN/Inf -> slow
        add_cbz(&sl, 1, 0, S1);
        movimm(S1, 0x3FE62E42FEFA39EFULL); // ln(2)
        fmov_d_x(28, S1);
        fmul_d(V_S0, V_S0, 28); // u = x * ln(2)
        fmul_d(V_S1, V_S0, V_S0); // u^2
        movimm(S1, kexp_c[13]);
        fmov_d_x(V_S2, S1);
        for (int ci = 12; ci >= 0; ci--) {
            movimm(S1, kexp_c[ci]);
            fmov_d_x(28, S1);
            fmadd_d(V_S2, V_S2, V_S0, 28);
        }
        fmadd_d(V_S0, V_S1, V_S2, V_S0); // u + u^2 * p(u)
        emit_store_cached_d(V_S0, S0);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 FB (FSINCOS) / D9 FE (FSIN) / D9 FF (FCOS) in extreme fast double mode
    if (esc == 1 && (m == 0xFB || m == 0xFE || m == 0xFF)) {
        static const u64 ksin_c[7] = {
            0xBFC5555555555555ULL, 0x3F81111111111111ULL, 0xBF2A01A01A01A01AULL,
            0x3EC71DE3A556C734ULL, 0xBE5AE64567F544E4ULL, 0x3DE6124613A86D09ULL,
            0xBD6AE7F3E733B81FULL,
        };
        static const u64 kcos_c[7] = {
            0xBFE0000000000000ULL, 0x3FA5555555555555ULL, 0xBF56C16C16C16C17ULL,
            0x3EFA01A01A01A01AULL, 0xBE927E4FB7789F5CULL, 0x3E21EED8EFF8D898ULL,
            0xBDA93974A8C07C9DULL,
        };
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        if (m == 0xFB) {
            // Check stack not full (ST(7) must be empty before pushing cos)
            add_imm(0, 0, 0, S1, S3, 7);
            ubfx(0, S1, S1, 0, 3);
            lsr_imm(0, S2, S3, 8);
            var_shift(0, 1, S2, S2, S1);
            add_tbz(&sl, 1, S2, 0);
        }
        emit_load_cached_d(S0, V_S0, &sl);
        fmov_x_d(S1, V_S0);
        ubfx(1, S2, S1, 0, 63);
        movimm(S5, 0x4090000000000000ULL); // 1024.0
        add_reg(1, 1, 1, XZR, S2, S5, 0);
        cset(S1, 2); // CS: >= 1024.0 or NaN/Inf -> slow
        add_cbz(&sl, 1, 0, S1);
        // Cody-Waite range reduction: k = round(x * (2/pi)), r = (x - k*PIO2_HI) - k*PIO2_LO
        movimm(S1, 0x3FE45F306DC9C883ULL); // 2/pi
        fmov_d_x(28, S1);
        fmul_d(V_S1, V_S0, 28);
        frintn_d(V_S1, V_S1);
        fcvtzs_w_d(S4, V_S1); // int32 k in S4
        movimm(S1, 0x3FF921FB54400000ULL); // PIO2_HI
        fmov_d_x(28, S1);
        fmsub_d(V_S0, V_S1, 28, V_S0);
        movimm(S1, 0x3DD0B4611A626331ULL); // PIO2_LO
        fmov_d_x(28, S1);
        fmsub_d(V_S0, V_S1, 28, V_S0); // V_S0 = r
        fmul_d(V_S1, V_S0, V_S0);      // V_S1 = r^2
        fmul_d(27, V_S0, V_S1);        // v27 = r^3
        // sin(r) -> V_S2
        movimm(S1, ksin_c[6]);
        fmov_d_x(V_S2, S1);
        for (int ci = 5; ci >= 0; ci--) {
            movimm(S1, ksin_c[ci]);
            fmov_d_x(28, S1);
            fmadd_d(V_S2, V_S2, V_S1, 28);
        }
        fmadd_d(V_S2, 27, V_S2, V_S0); // V_S2 = s = sin(r)
        // cos(r) -> 29
        movimm(S1, kcos_c[6]);
        fmov_d_x(29, S1);
        for (int ci = 5; ci >= 0; ci--) {
            movimm(S1, kcos_c[ci]);
            fmov_d_x(28, S1);
            fmadd_d(29, 29, V_S1, 28);
        }
        movimm(S1, 0x3FF0000000000000ULL); // 1.0
        fmov_d_x(28, S1);
        fmadd_d(29, V_S1, 29, 28); // v29 = c = cos(r)
        // Quadrant adjustment using k in S4:
        // if (k & 1): (s, c) = (c, -s)
        u32 *b_k0 = tr_cc;
        tbz(0, S4, 0, 0);
        fneg_d(28, V_S2);          // v28 = -s
        E(0x1E604000u | (29u << 5) | V_S2); // fmov d(V_S2), d29  (s = c)
        E(0x1E604000u | (28u << 5) | 29u);  // fmov d29, d28      (c = -s)
        *b_k0 |= ((u32)(tr_cc - b_k0) & 0x3fffu) << 5;
        // if (k & 2): (s, c) = (-s, -c)
        u32 *b_k1 = tr_cc;
        tbz(0, S4, 1, 0);
        fneg_d(V_S2, V_S2);
        fneg_d(29, 29);
        *b_k1 |= ((u32)(tr_cc - b_k1) & 0x3fffu) << 5;
        // Clear C2 (bit 26) in S3
        movimm(S1, 1u << 26);
        logic_reg(0, 0, 1, S3, S3, S1);
        if (m == 0xFE) {
            emit_store_cached_d(V_S2, S0);
            ldst(0, 4, S3, (Addr){.base = CTX, .imm = __builtin_offsetof(EngineCtx, fp_top)});
        } else if (m == 0xFF) {
            emit_store_cached_d(29, S0);
            ldst(0, 4, S3, (Addr){.base = CTX, .imm = __builtin_offsetof(EngineCtx, fp_top)});
        } else {
            // FSINCOS: store sin in ST(0), push cos onto new ST(0) (updates fp_top/sw)
            emit_store_cached_d(V_S2, S0);
            fmov_x_d(S0, 29);
            emit_push_cached_x64(S0, &sl);
        }
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 FA (FSQRT) / D9 FC (FRNDINT)
    if (esc == 1 && (m == 0xFA || m == 0xFC)) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        if (m == 0xFA)
            fsqrt_d(V_S0, V_S0);
        else
            emit_fcw_round_dispatch(2);
        emit_store_cached_d(V_S0, S0);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 C0..C7: FLD ST(i)
    if (esc == 1 && reg == 0) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, rm, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        fmov_x_d(S0, V_S0);
        emit_push_cached_x64(S0, &sl);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 C8..CF: FXCH ST(i)
    if (esc == 1 && reg == 1) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_st_phys_nonempty(AD, rm, &sl);
        if (rm != 0) {
            emit_load_cached_d(S0, V_S0, &sl);
            emit_load_cached_d(AD, V_S1, &sl);
            fmov_x_d(S4, V_S1);
            fmov_x_d(S5, V_S0);
            add_reg(1, 0, 0, S1, CTX, S0, 3);
            ldst(0, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
            add_reg(1, 0, 0, S1, CTX, AD, 3);
            ldst(0, 8, S5, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
        }
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D9 E0 (FCHS) / D9 E1 (FABS)
    if (esc == 1 && (m == 0xE0 || m == 0xE1)) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        fmov_x_d(S4, V_S0);
        movimm(S5, 1ULL << 63);
        if (m == 0xE0)
            logic_reg(1, 2, 0, S4, S4, S5);
        else
            logic_reg(1, 0, 1, S4, S4, S5);
        add_reg(1, 0, 0, S1, CTX, S0, 3);
        ldst(0, 8, S4, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // DD C0..C7: FFREE ST(i)
    if (esc == 5 && reg == 0) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        add_imm(0, 0, 0, S0, S3, (u32)rm);
        ubfx(0, S0, S0, 0, 3);
        emit_clear_cached_bit(S0);
        movimm(S1, 1);
        var_shift(0, 0, S1, S1, S0);
        lsl_imm(0, S1, S1, 8);
        logic_reg(0, 0, 1, S3, S3, S1);
        ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // DD D0..DF: FST/FSTP ST(i)
    if (esc == 5 && (reg == 2 || reg == 3)) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        if (rm != 0) {
            emit_load_cached_d(S0, V_S0, &sl);
            add_imm(0, 0, 0, AD, S3, (u32)rm);
            ubfx(0, AD, AD, 0, 3);
            emit_store_cached_d(V_S0, AD);
            movimm(S1, 1);
            var_shift(0, 0, S1, S1, AD);
            lsl_imm(0, S1, S1, 8);
            logic_reg(0, 1, 0, S3, S3, S1);
            if (reg == 2)
                ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
        }
        if (reg == 3)
            emit_pop_st0(S0);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // DE D9 (FCOMPP) / DA E9 (FUCOMPP)
    if ((esc == 6 && m == 0xD9) || (esc == 2 && m == 0xE9)) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_st_phys_nonempty(AD, 1, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        emit_load_cached_d(AD, V_S1, &sl);
        emit_fcom_body(S0, true); // pops ST(0), S3 updated
        emit_pop_st0(AD);         // pops ST(1)
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // DB E8..F7 (FUCOMI/FCOMI) & DF E8..F7 (FUCOMIP/FCOMIP)
    if ((esc == 3 || esc == 7) && (reg == 5 || reg == 6)) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_st_phys_nonempty(AD, rm, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        emit_load_cached_d(AD, V_S1, &sl);
        fcmp_d(V_S0, V_S1);
        movimm(S4, 0x20000000u); // > : C=1, Z=0
        movimm(S1, 0x00000000u);
        csel(0, S4, S1, S4, 4);  // MI (<) : C=0, Z=0
        movimm(S1, 0x60000000u);
        csel(0, S4, S1, S4, 0);  // EQ (==) : C=1, Z=1
        movimm(S1, 0x40000000u);
        csel(0, S4, S1, S4, 6);  // VS (unordered) : C=0, Z=1
        cset(PFR, 7);            // VC -> 1 (PF=0), VS -> 0 (PF=1)
        mov_reg(1, AFR, PFR);
        msr_nzcv(S4);
        if (esc == 7)
            emit_pop_st0(S0);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D8 D0..DF (FCOM/FCOMP ST(i)) and DD E0..EF (FUCOM/FUCOMP ST(i))
    if ((esc == 0 && (reg == 2 || reg == 3)) || (esc == 5 && (reg == 4 || reg == 5))) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_st_phys_nonempty(AD, rm, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        emit_load_cached_d(AD, V_S1, &sl);
        emit_fcom_body(S0, (reg & 1) != 0);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }

    // D8 / DC / DE register-register binary arithmetic
    if ((esc == 0 || esc == 4 || esc == 6) && (reg == 0 || reg == 1 || reg >= 4)) {
        SlowList sl = {.n = 0};
        emit_x87_guard(&sl);
        emit_st_phys_nonempty(S0, 0, &sl);
        emit_st_phys_nonempty(AD, rm, &sl);
        emit_load_cached_d(S0, V_S0, &sl);
        emit_load_cached_d(AD, V_S1, &sl);
        int dst_phys = (esc == 0) ? S0 : AD;
        if (esc == 0) {
            switch (reg) {
                case 0: fadd_d(V_S0, V_S0, V_S1); break;
                case 1: fmul_d(V_S0, V_S0, V_S1); break;
                case 4: fsub_d(V_S0, V_S0, V_S1); break;
                case 5: fsub_d(V_S0, V_S1, V_S0); break;
                case 6: fdiv_d(V_S0, V_S0, V_S1); break;
                case 7: fdiv_d(V_S0, V_S1, V_S0); break;
            }
        } else {
            switch (reg) {
                case 0: fadd_d(V_S0, V_S1, V_S0); break;
                case 1: fmul_d(V_S0, V_S1, V_S0); break;
                case 4: fsub_d(V_S0, V_S0, V_S1); break;
                case 5: fsub_d(V_S0, V_S1, V_S0); break;
                case 6: fdiv_d(V_S0, V_S0, V_S1); break;
                case 7: fdiv_d(V_S0, V_S1, V_S0); break;
            }
        }
        emit_store_cached_d(V_S0, dst_phys);
        if (esc == 6)
            emit_pop_st0(S0);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        patch_b(done);
        return true;
    }
    return false;
}

// A bounded, straight-line register region. Keep the complete FP80 payload,
// including the contents of empty slots (FLDENV can make them visible again).
// Slot indices are relative to the entry TOP; host registers are SSA-like
// values shared by FLD/FST and renamed by FXCH. The slow copy starts with
// untouched architectural state. An optional FLD at the entry may read guest
// memory before any architectural writes or register-only work.
typedef struct {
    u8 dst, src;
    bool add;
} X87RegionStep;

typedef struct {
    X87RegionStep step[X87_REGION_LIMIT];
    u8 v[8], top;
    u8 full, empty, input_full, input_empty;
    u8 computed, load, adds;
    bool mem_load;
} X87Region;

static bool region_append(X87Region *r, const Insn *in, int i) {
    if (in->op != OP_X87 || !in->rm_reg || in->sub >= 8)
        return false;
    int form = in->sub << 8 | (in->opc & 0xf8);
    int p = r->top, q = (p + (in->opc & 7)) & 7;
    bool push = form == 0x1c0, swap = form == 0x1c8;
    bool pop = form == 0x5d8 || form == 0x6c0;
    bool add = form == 0xc0 || form == 0x4c0 || form == 0x6c0;
    if (!(push || swap || pop || add || form == 0x5d0))
        return false;

    // Doubling an aliased value is the only arithmetic specialized here.
    // Copy/exchange regions must not acquire the numeric guards of unrelated
    // arithmetic: a failed guard would replay the entire region in software.
    if (add && (r->mem_load || r->v[p] != r->v[q]))
        return false;
    int dst = push ? (p + 7) & 7 : form == 0xc0 ? p : q;
    int src = push ? q : p;
    u8 reads = (1u << src) | ((add || swap) ? 1u << q : 0);
    u8 known = r->full | r->empty;
    u8 full = r->full | (r->input_full & ~known);
    u8 empty = r->empty | (r->input_empty & ~known);
    if ((reads & empty) || (push && (full & (1u << dst))))
        return false;
    r->input_full |= reads & ~known;
    if (push)
        r->input_empty |= (1u << dst) & ~known;

    if (add) {
        int input = r->v[p];
        r->load |= (1u << input) & ~r->computed;
        unsigned used = 0;
        for (int slot = 0; slot < 8; slot++)
            if (slot != dst)
                used |= 1u << r->v[slot];
        int out = __builtin_ctz(~used);
        r->step[i] = (X87RegionStep){.dst = out, .src = input, .add = true};
        r->computed |= 1u << out;
        r->v[dst] = out;
        r->adds++;
    } else if (swap) {
        u8 v = r->v[p];
        r->v[p] = r->v[q];
        r->v[q] = v;
    } else {
        r->v[dst] = r->v[src];
    }

    r->full |= 1u << dst;
    r->empty &= ~(1u << dst);
    if (push)
        r->top = dst;
    else if (pop) {
        r->top = (p + 1) & 7;
        r->full &= ~(1u << p);
        r->empty |= 1u << p;
    }
    return true;
}

static void region_phys(int p) {
    if (p) {
        add_imm(0, 0, 0, AD, S2, p);
        ubfx(0, AD, AD, 0, 3);
    } else {
        mov_reg(0, AD, S2);
    }
}

// Each resident value carries either raw FP80 or unchanged legacy FP64
// bits. Lane 1 contains the FP80 sign/exponent or the FP64 marker (bit 16).
// Keep the shadow bits moving with their values. Shuffles need no conversion.
static void region_slot(int p, int v, bool load, bool count_words) {
    u32 *start = tr_cc;
    region_phys(p);
    v += V_S0;
    add_reg(1, 0, 0, S1, CTX, AD, 3);
    if (load) {
        var_shift(0, 1, S0, LR, AD);
    } else {
        fmov_x_d(S0, v);
        E(0x4e183c00u | (u32)v << 5 | S4); // umov xS4, v.d[1]
    }
    u32 *raw = tr_cc;
    tbz(0, load ? S0 : S4, load ? 0 : 16, 0);
    ldst(load, 8, S0, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
    if (load) {
        fmov_d_x(v, S0);
        movimm(S0, 1u << 16);
        E(0x4e181c00u | (u32)S0 << 5 | (u32)v); // ins v.d[1], xS0
    } else {
        movimm(S0, 1);
        var_shift(0, 0, S0, S0, AD);
        logic_reg(1, 1, 0, LR, LR, S0);
    }
    if (count_words)
        add_imm_lsl12(1, 0, 0, LR, LR, (u32)(tr_cc - start + 1)); // includes the branch to the join
    u32 *done = tr_cc;
    b_rel(0);
    patch_tbz_here(raw);
    u32 *raw_start = tr_cc;
    ldst(load, 8, S0, (Addr){.base = S1, .imm = offsetof(EngineCtx, mm)});
    if (load)
        fmov_d_x(v, S0);
    // The generic LDRH/STRH addressing helper can use S4 for large offsets.
    // Reload the store payload into S0 before using that helper.
    if (!load)
        E(0x4e183c00u | (u32)v << 5 | S0);
    add_reg(1, 0, 0, S1, CTX, AD, 1);
    ldst(load, 2, S0, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_exp)});
    if (load) {
        E(0x4e181c00u | (u32)S0 << 5 | (u32)v);
    } else {
        movimm(S0, 1);
        var_shift(0, 0, S0, S0, AD);
        logic_reg(1, 0, 1, LR, LR, S0);
    }
    if (count_words)
        add_imm_lsl12(1, 0, 0, LR, LR, (u32)(raw - start + 1 + tr_cc - raw_start));
    patch_b(done);
}

// Both operands are the same virtual value. Doubling a normal at PC=64
// changes only the exponent. Handle values in either backing representation.
static void region_double(const X87RegionStep *s, SlowList *sl, bool count_words) {
    u32 *start = tr_cc;
    int src = V_S0 + s->src, dst = V_S0 + s->dst;
    E(0x4e183c00u | (u32)src << 5 | S0);
    fmov_x_d(S1, src);
    u32 *raw = tr_cc;
    tbz(0, S0, 16, 0);
    ubfx(1, AD, S1, 52, 11);
    add_cbz(sl, 0, 0, AD);
    add_imm(0, 0, 0, AD, AD, 2);
    add_tbz(sl, 1, AD, 11);
    movimm(AD, 1ULL << 52);
    add_reg(1, 0, 0, S1, S1, AD, 0);
    if (count_words)
        add_imm_lsl12(1, 0, 0, LR, LR, (u32)(tr_cc - start + 3));
    u32 *done = tr_cc;
    b_rel(0);
    patch_tbz_here(raw);
    u32 *raw_start = tr_cc;
    ubfx(0, AD, S0, 0, 15);
    add_cbz(sl, 0, 0, AD);
    add_imm(0, 0, 0, AD, AD, 2);
    add_tbz(sl, 1, AD, 15);
    add_tbz(sl, 0, S1, 63);
    add_imm(0, 0, 0, S0, S0, 1);
    if (count_words)
        add_imm_lsl12(1, 0, 0, LR, LR, (u32)(raw - start + 1 + tr_cc - raw_start + 2));
    patch_b(done);
    fmov_d_x(dst, S1);
    E(0x4e181c00u | (u32)S0 << 5 | (u32)dst);
}

static void region_rotate_mask(int reg, unsigned mask) {
    movimm(reg, mask | mask << 8);
    var_shift(0, 0, reg, reg, S2);
    ubfx(0, reg, reg, 8, 8);
}

static void region_update_tags(unsigned mask, bool set) {
    if (!mask)
        return;
    region_rotate_mask(S0, mask);
    logic_sh(0, set ? 1 : 0, !set, S3, S3, S0, 0, 8);
}

static void region_shadow_slot(int p, int v, bool load) {
    size_t offset = offsetof(EngineCtx, fp_d);
    _Static_assert(offsetof(EngineCtx, fp_d) % 8 == 0 && offsetof(EngineCtx, fp_d) / 8 < 4096,
                   "fp_d must fit the unsigned LDR/STR D immediate");
    region_phys(p);
    add_reg(1, 0, 0, S1, CTX, AD, 3);
    E((load ? 0xfd400000u : 0xfd000000u) | ((u32)offset / 8) << 10 | S1 << 5 | (u32)(V_S0 + v));
}

// One format guard replaces all the per-slot representation checks when
// every live input has the same backing. Values stay as raw bits in D regs.
static u32 *region_shadow_only(const X87Region *r, u8 dirty, bool count_words, u32 *variable_words) {
    if (r->adds || !dirty)
        return NULL;
    if (r->load) {
        region_rotate_mask(S0, r->load);
        logic_reg(0, 0, 1, S0, S0, LR);
    }
    u32 *mixed = tr_cc;
    if (r->load)
        cbz(1, 0, S0, 0);
    u32 *start = tr_cc;
    for (int p = 0; p < 8; p++)
        if (r->load & (1u << p))
            region_shadow_slot(p, p, true);
    for (int p = 0; p < 8; p++)
        if (dirty & (1u << p))
            region_shadow_slot(p, r->v[p], false);
    region_rotate_mask(S0, dirty);
    logic_reg(1, 1, 0, LR, LR, S0);
    if (!r->load)
        return NULL; // FLD is the sole input, so this is the only path.
    if (count_words)
        add_imm_lsl12(1, 0, 0, LR, LR, (u32)(tr_cc - start + 1));
    u32 *done = tr_cc;
    b_rel(0);
    *variable_words += (u32)(tr_cc - start);
    patch_cbz_here(mixed);
    return done;
}

static void count_x87_with_scratch(size_t field, int scratch) {
    ldst(1, 4, scratch, (Addr){.base = CTX, .imm = offsetof(EngineCtx, profile_x87_helpers)});
    u32 *skip = tr_cc;
    cbz(0, 0, scratch, 0);
    ldst(1, 8, scratch, (Addr){.base = CTX, .imm = field});
    add_imm(1, 0, 0, scratch, scratch, 1);
    ldst(0, 8, scratch, (Addr){.base = CTX, .imm = field});
    patch_cbz_here(skip);
}

static void region_count(size_t field) { count_x87_with_scratch(field, S0); }

// The address and raw value remain intact until the final guard passes. The
// slow copy can use the result directly, including for a read serviced as MMIO.
static u32 region_finish_fld(const Insn *in, SlowList *sl, bool count_words) {
    bool m32 = in->sub == 1;
    ubfx(!m32, S0, S5, m32 ? 23 : 52, m32 ? 8 : 11);
    add_imm(0, 0, 0, S1, S0, 1);
    add_tbz(sl, 1, S1, m32 ? 8 : 11); // infinity or NaN
    u32 *past_zero = tr_cc;
    cbz(1, 0, S0, 0);
    u32 *zero_start = tr_cc;
    lsl_imm(!m32, S0, S5, 1);
    add_cbz(sl, 1, !m32, S0); // subnormal (signed zero is exact)
    if (count_words)
        add_imm_lsl12(1, 0, 0, LR, LR, (u32)(tr_cc - zero_start));
    u32 zero_words = (u32)(tr_cc - zero_start);
    patch_cbz_here(past_zero);

    if (m32) {
        fmov_s_w(V_S0 + 7, S5);
        fcvt_d_s(V_S0 + 7, V_S0 + 7);
    } else {
        fmov_d_x(V_S0 + 7, S5);
    }
    movimm(S0, 1u << 16);
    E(0x4e181c00u | (u32)S0 << 5 | (V_S0 + 7));
    ldst(0, 8, AD, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fdp)});
    int sel = in->seg == 1 ? 4 : in->seg == 2 ? 5 : 3;
    ldst(1, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, seg_sel) + 2 * sel});
    ldst(0, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fds)});
    return zero_words;
}

int emit_x87_region(const Insn *list, int max) {
    X87Region r = {.v = {0, 1, 2, 3, 4, 5, 6, 7}};
    const Insn *first = &list[0];
    r.mem_load = !first->rm_reg && (first->sub == 1 || first->sub == 5) && !(first->opc & 0x38);
    int n = 0;
    if (r.mem_load) {
        r.top = 7;
        r.full = r.input_empty = r.computed = 1u << 7;
        n++;
    }
    while (n < max && n < X87_REGION_LIMIT && region_append(&r, &list[n], n))
        n++;
    if (n < 2)
        return 0;

    u8 dirty = 0;
    for (int p = 0; p < 8; p++) {
        u8 bit = 1u << r.v[p];
        if (r.v[p] != p || (r.computed & bit)) {
            dirty |= 1u << p;
            r.load |= bit & ~r.computed;
        }
    }

    u32 *start = tr_cc;
    u32 variable_words = 0;
    // Persistent AOT code may have been generated without the profiler.
    bool count_words = tr_profile_enabled() && !tr_aot_active;
    SlowList early = {0}, after_load = {0};
    ldst(1, 8, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, cr0)});
    add_tbz(&early, 1, S0, 2);
    add_tbz(&early, 1, S0, 3);
    ldst(1, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
    add_tbz(&early, 1, S3, 23);
    if (r.mem_load) {
        // An unmasked exception must be evaluated before any memory side effects.
        ldst(1, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fcw)});
        movimm(S1, 0x3f);
        logic_reg(0, 0, 1, S0, S1, S0);
        add_cbz(&early, 1, 0, S0);
        int addr = addr_reg(first);
        if (addr != AD)
            mov_reg(1, AD, addr);
        ldst(1, first->sub == 1 ? 4 : 8, S5, (Addr){.base = AD});
    }
    SlowList *sl = r.mem_load ? &after_load : &early;
    ldst(1, 8, LR, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    if (r.adds) {
        ldst(1, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fcw)});
        add_tbz(sl, 0, S0, 8);
        add_tbz(sl, 0, S0, 9);
    }
    ubfx(0, S2, S3, 0, 3);
    ubfx(0, S0, S3, 8, 8);
    logic_sh(0, 1, 0, S0, S0, S0, 0, 8);
    var_shift(0, 1, S0, S0, S2);
    movimm(S1, r.input_full | r.input_empty);
    logic_reg(0, 0, 0, S0, S0, S1);
    movimm(S1, r.input_full);
    logic_reg(0, 2, 0, S0, S0, S1);
    add_cbz(sl, 1, 0, S0);

    if (r.mem_load)
        variable_words += region_finish_fld(first, sl, count_words);
    u32 *shadow_done = region_shadow_only(&r, dirty, count_words, &variable_words);
    bool all_values_from_fld = r.mem_load && !r.load;
    if (!all_values_from_fld) {
        for (int p = 0; p < 8; p++) {
            if (!(r.load & (1u << p)))
                continue;
            u32 *site = tr_cc;
            region_slot(p, p, true, count_words);
            variable_words += (u32)(tr_cc - site);
        }
        for (int i = 0; i < n; i++) {
            if (!r.step[i].add)
                continue;
            u32 *site = tr_cc;
            region_double(&r.step[i], sl, count_words);
            variable_words += (u32)(tr_cc - site);
        }
        for (int p = 0; p < 8; p++) {
            if (!(dirty & (1u << p)))
                continue;
            u32 *site = tr_cc;
            region_slot(p, r.v[p], false, count_words);
            variable_words += (u32)(tr_cc - site);
        }
    }
    if (shadow_done)
        patch_b(shadow_done);
    if (dirty) {
        ubfx(0, S0, LR, 0, 8);
        ldst(0, 8, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    }
    region_update_tags(r.full & ~r.input_full, true);
    region_update_tags(r.empty & ~r.input_empty, false);
    if (r.top) {
        region_phys(r.top);
        bfi(0, S3, AD, 0, 3);
    }
    movimm(S0, 1u << 25); // C1 is clear after all successful operations here.
    logic_reg(0, 0, 1, S3, S3, S0);
    ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});

    const Insn *last = &list[n - 1];
    tr_emit_movimm_gva(S0, last->rip, tr_compat);
    ldst(0, 8, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fip)});
    movimm(S0, (u32)last->sub << 8 | last->opc);
    ldst(0, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fop)});
    ldst(1, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, seg_sel) + 2});
    ldst(0, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fcs)});

    if (count_words) {
        u32 base_words = (u32)(tr_cc - start) - variable_words + 1; // branch to the join
        lsr_imm(1, S1, LR, 12);
        add_imm(1, 0, 0, S1, S1, base_words);
        size_t offset = offsetof(EngineCtx, stat_x87_region_host_words);
        ldst(1, 8, S0, (Addr){.base = CTX, .imm = offset});
        add_reg(1, 0, 0, S0, S0, S1, 0);
        ldst(0, 8, S0, (Addr){.base = CTX, .imm = offset});
    }
    region_count(offsetof(EngineCtx, stat_x87_region_commit));
    u32 *done = tr_cc;
    b_rel(0);
    patch_slow(&early);
    region_count(offsetof(EngineCtx, stat_x87_region_slow));
    int first_reg = 0;
    if (r.mem_load) {
        call_monitor_flags(first, X87_REQUIRE_MASKED);
        u32 *next = tr_cc;
        b_rel(0);
        patch_slow(&after_load);
        region_count(offsetof(EngineCtx, stat_x87_region_slow));
        mov_reg(1, S0, S5);
        call_monitor_flags(first, X87_REQUIRE_MASKED);
        patch_b(next);
        first_reg = 1;
    }
    for (int i = first_reg; i < n; i++)
        call_monitor_flags(&list[i], X87_REQUIRE_MASKED);
    patch_b(done);
    return n;
}

static void pc53_check_range(int bits, int fraction, int exponent, bool multiply, SlowList *slow) {
    bool wide = fraction == 52;
    lsl_imm(wide, S1, bits, 1);
    u32 *zero = tr_cc;
    cbz(0, wide, S1, 0);
    ubfx(wide, S1, bits, fraction, exponent);
    unsigned min = wide ? (multiply ? 573 : 64) : 1;
    unsigned end = wide ? (multiply ? 1474 : 2046) : 255;
    add_imm(0, 1, 0, S4, S1, min);
    add_tbz(slow, 1, S4, 31);
    add_imm(0, 1, 0, S4, S1, end);
    add_tbz(slow, 0, S4, 31);
    patch_cbz_here(zero);
}

// Load without narrowing an authoritative FP80 slot. In addition to signed
// zero, accept only normals that are exactly representable as binary64.
static void pc53_load(int phys, int vd, bool multiply, SlowList *slow) {
    ldst(1, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    var_shift(0, 1, S4, S4, phys);
    add_reg(1, 0, 0, S1, CTX, phys, 3);
    u32 *raw = tr_cc;
    tbz(0, S4, 0, 0);
    ldst(1, 8, S2, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
    u32 *loaded = tr_cc;
    b_rel(0);
    patch_tbz_here(raw);
    ldst(1, 8, S2, (Addr){.base = S1, .imm = offsetof(EngineCtx, mm)});
    add_reg(1, 0, 0, S1, CTX, phys, 1);
    ldst(1, 2, S5, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_exp)});
    ubfx(0, S1, S5, 0, 15);
    u32 *normal = tr_cc;
    cbz(1, 0, S1, 0);
    add_cbz(slow, 1, 1, S2);
    lsr_imm(0, S2, S5, 15);
    lsl_imm(1, S2, S2, 63);
    u32 *zero = tr_cc;
    b_rel(0);
    patch_cbz_here(normal);
    add_tbz(slow, 0, S2, 63);
    ubfx(0, S4, S2, 0, 11);
    add_cbz(slow, 1, 0, S4);
    movimm(S4, 15360);
    add_reg(0, 1, 0, S1, S1, S4, 0);
    lsr_imm(0, S4, S1, 11);
    add_cbz(slow, 1, 0, S4);
    ubfx(1, S2, S2, 11, 52);
    bfi(1, S2, S1, 52, 11);
    ubfx(0, S5, S5, 15, 1);
    bfi(1, S2, S5, 63, 1);
    // A normal FP80 input must not acquire a binary64 zero/subnormal encoding.
    add_cbz(slow, 0, 0, S1);
    patch_b(zero);
    patch_b(loaded);

    pc53_check_range(S2, 52, 11, multiply, slow);
    fmov_d_x(vd, S2);
}

static void pc53_memory_operand(int esc, bool multiply, SlowList *slow) {
    switch (esc) {
        case 0:
            pc53_check_range(LR, 23, 8, multiply, slow);
            fmov_s_w(V_S1, LR);
            fcvt_d_s(V_S1, V_S1);
            break;
        case 4:
            pc53_check_range(LR, 52, 11, multiply, slow);
            fmov_d_x(V_S1, LR);
            break;
        case 6:
            sbfx(0, S1, LR, 0, 16);
            scvtf_d_w(V_S1, S1);
            break;
        default: // DA m32int
            scvtf_d_w(V_S1, LR);
            break;
    }
}

static void pc53_calculate(int reg) {
    E(0xd53b4420u | S4); // MRS FPSR
    if (reg >= 4) {
        int negate = reg == 4 ? V_S1 : V_S0;
        fneg_d(negate, negate);
    }
    // FastTwoSum. The exact residual gives both x87 precision status and
    // the direction of rounding, independently of the SSE status flags.
    fmov_x_d(S1, V_S0);
    fmov_x_d(S2, V_S1);
    lsl_imm(1, S1, S1, 1);
    lsl_imm(1, S2, S2, 1);
    mrs_nzcv(S5);
    add_reg(1, 1, 1, XZR, S1, S2, 0);
    const int big = V_S2, small = 27;
    E(0x1e600c00u | V_S1 << 16 | 2u << 12 | V_S0 << 5 | (u32)big); // FCSEL HS
    E(0x1e600c00u | V_S0 << 16 | 2u << 12 | V_S1 << 5 | (u32)small);
    msr_nzcv(S5);
    fadd_d(V_S0, big, small);
    fsub_d(V_S1, V_S0, big);
    fsub_d(V_S1, small, V_S1);
}

static void pc53_phys(int phys, int st, SlowList *slow) {
    if (st)
        add_imm(0, 0, 0, phys, S3, st);
    ubfx(0, phys, st ? phys : S3, 0, 3);
    var_shift(0, 1, S1, S3, phys);
    add_tbz(slow, 0, S1, 8);
}

// Load a canonical normal FP80 operand, expanding a binary64 shadow exactly
// when that is the authoritative representation. Vd holds {m, sign:exponent}.
static void fp80_load_normal(int phys, int vd, SlowList *slow) {
    ldst(1, 8, S4, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_d_valid)});
    var_shift(0, 1, S4, S4, phys);
    add_reg(1, 0, 0, S1, CTX, phys, 3);
    u32 *raw = tr_cc;
    tbz(0, S4, 0, 0);
    ldst(1, 8, S2, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_d)});
    ubfx(1, S1, S2, 52, 11);
    add_cbz(slow, 0, 0, S1);
    add_imm(0, 0, 0, S4, S1, 1);
    add_tbz(slow, 1, S4, 11);
    movimm(S4, 15360); // binary80 bias minus binary64 bias
    add_reg(0, 0, 0, S5, S1, S4, 0);
    lsr_imm(1, S4, S2, 63);
    bfi(0, S5, S4, 15, 1);
    lsl_imm(1, S2, S2, 11);
    movimm(S4, 1ULL << 63);
    logic_reg(1, 1, 0, S2, S2, S4);
    u32 *loaded = tr_cc;
    b_rel(0);

    patch_tbz_here(raw);
    ldst(1, 8, S2, (Addr){.base = S1, .imm = offsetof(EngineCtx, mm)});
    add_reg(1, 0, 0, S1, CTX, phys, 1);
    ldst(1, 2, S5, (Addr){.base = S1, .imm = offsetof(EngineCtx, fp_exp)});
    ubfx(0, S1, S5, 0, 15);
    add_cbz(slow, 0, 0, S1);
    add_imm(0, 0, 0, S4, S1, 1);
    add_tbz(slow, 1, S4, 15);
    add_tbz(slow, 0, S2, 63);
    patch_b(loaded);
    fmov_d_x(vd, S2);
    E(0x4e181c00u | (u32)S5 << 5 | (u32)vd); // INS vd.d[1], xS5
}

static void emit_x87_arith_commit(const Insn *in, bool mem) {
    if (!mem && in->sub == 6) {
        // Retain the popped slot's payload, since a later FLDENV can retag it.
        movimm(S1, 0x100);
        var_shift(0, 0, S1, S1, S0);
        logic_reg(0, 0, 1, S3, S3, S1);
        add_imm(0, 0, 0, S1, S0, 1);
        bfi(0, S3, S1, 0, 3);
    }
    ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
    tr_emit_movimm_gva(S0, in->rip, tr_compat);
    ldst(0, 8, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fip)});
    movimm(S0, (u32)in->sub << 8 | in->opc);
    ldst(0, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fop)});
    ldst(1, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, seg_sel) + 2});
    ldst(0, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fcs)});
    if (mem) {
        ldst(0, 8, AD, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fdp)});
        int sel = in->seg == 1 ? 4 : in->seg == 2 ? 5 : 3;
        ldst(1, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, seg_sel) + 2 * sel});
        ldst(0, 2, S0, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fds)});
    }
}

// S1/S2 are explicit-integer significands. S4 is the exponent for a
// product whose bit 127 is set. Return its normalized hi:lo in S1:LR.
static void normalize_product(void) {
    mul(1, LR, S1, S2);
    umulh(S1, S1, S2);
    u32 *normalized = tr_cc;
    tbz(1, S1, 63, 0);
    extr(1, S1, S1, LR, 63);
    lsl_imm(1, LR, LR, 1);
    add_imm(0, 1, 0, S4, S4, 1);
    patch_tbz_here(normalized);
}

// Return the rounded significand in S1 and update the pending x87 status.
static void round_normal_product(int precision) {
    if (precision == 53) {
        // Each input significand was widened by 11 bits. The product's
        // bottom 22 bits are therefore zero even before normalization.
        extr(1, LR, S1, LR, 11);
        lsr_imm(1, S1, S1, 11);
    }
    movimm(S2, 1u << 25);
    logic_reg(0, 0, 1, S3, S3, S2); // C1
    u32 *exact = tr_cc;
    cbz(0, 1, LR, 0);
    movimm(S2, 1u << 21);
    logic_reg(0, 1, 0, S3, S3, S2); // sticky PE
    u32 *below_half = tr_cc;
    tbz(0, LR, 63, 0);
    lsl_imm(1, S2, LR, 1);
    u32 *above_half = tr_cc;
    cbz(1, 1, S2, 0);
    u32 *ties_even = tr_cc;
    tbz(0, S1, 0, 0);
    patch_cbz_here(above_half);
    movimm(S2, 1u << 25);
    logic_reg(0, 1, 0, S3, S3, S2);
    add_imm(1, 0, 0, S1, S1, 1);
    u32 *no_carry = tr_cc;
    if (precision == 53)
        tbz(0, S1, 53, 0);
    else
        cbz(1, 1, S1, 0);
    movimm(S1, 1ULL << (precision - 1));
    add_imm(0, 0, 0, S4, S4, 1);
    if (precision == 53)
        patch_tbz_here(no_carry);
    else
        patch_cbz_here(no_carry);
    patch_tbz_here(ties_even);
    patch_tbz_here(below_half);
    patch_cbz_here(exact);
}

// Both binary64 operands are exact x87 values. The exponent bounds checked
// by pc53_load/pc53_memory_operand also cover the rounded product.
static void pc53_multiply(void) {
    fmov_x_d(S1, V_S0);
    fmov_x_d(S2, V_S1);
    logic_reg(1, 2, 0, S4, S1, S2);
    lsr_imm(1, S4, S4, 63);
    fmov_d_x(V_S2, S4);
    ubfx(1, S4, S1, 52, 11);
    ubfx(1, S5, S2, 52, 11);
    SlowList zero = {0};
    add_cbz(&zero, 0, 0, S4);
    add_cbz(&zero, 0, 0, S5);
    add_reg(0, 0, 0, S4, S4, S5, 0);
    add_imm(0, 1, 0, S4, S4, 1022);
    lsl_imm(1, S1, S1, 11);
    lsl_imm(1, S2, S2, 11);
    movimm(S5, 1ULL << 63);
    logic_reg(1, 1, 0, S1, S1, S5);
    logic_reg(1, 1, 0, S2, S2, S5);
    normalize_product();
    round_normal_product(53);
    ubfx(1, S1, S1, 0, 52);
    bfi(1, S1, S4, 52, 11);
    u32 *done = tr_cc;
    b_rel(0);
    patch_slow(&zero);
    movimm(S2, 1u << 25);
    logic_reg(0, 0, 1, S3, S3, S2);
    mov_reg(1, S1, XZR);
    patch_b(done);
    fmov_x_d(S2, V_S2);
    bfi(1, S1, S2, 63, 1);
    fmov_d_x(V_S0, S1);
}

// PC=64, RC=nearest, fully masked. All arithmetic and rounding here are
// integer operations, so neither FPSR nor FPCR needs saving or updating.
static void fp80_mul_register(const Insn *in) {
    SlowList slow = {0};
    movimm(S2, 0xf3f); // PC, RC and exception masks in the dispatcher's FCW
    logic_reg(0, 0, 0, S1, S1, S2);
    add_imm(0, 1, 0, S1, S1, 0x33f);
    add_cbz(&slow, 1, 0, S1);
    emit_x87_guard(&slow);
    pc53_phys(S0, 0, &slow);
    pc53_phys(AD, in->opc & 7, &slow);
    fp80_load_normal(S0, V_S0, &slow);
    fp80_load_normal(AD, V_S1, &slow);

    E(0x4e183c00u | V_S0 << 5 | S4); // UMOV xS4, vS0.d[1]
    E(0x4e183c00u | V_S1 << 5 | S5);
    logic_reg(0, 2, 0, S2, S4, S5);
    ubfx(0, S2, S2, 15, 1);
    fmov_d_x(V_S2, S2);
    ubfx(0, S4, S4, 0, 15);
    ubfx(0, S5, S5, 0, 15);
    add_reg(0, 0, 0, S4, S4, S5, 0);
    movimm(S5, 16382); // FP80 bias minus one, for a product with bit 127 set
    add_reg(0, 1, 0, S4, S4, S5, 0);
    fmov_x_d(S1, V_S0);
    fmov_x_d(S2, V_S1);
    normalize_product();

    // Leave exponent endpoints to software. The upper accepted exponent
    // has room for the carry produced by rounding a maximal significand.
    add_cbz(&slow, 0, 0, S4);
    add_tbz(&slow, 1, S4, 31);
    add_imm(0, 0, 0, S2, S4, 2);
    add_tbz(&slow, 1, S2, 15);
    round_normal_product(64);

    fmov_x_d(S2, V_S2);
    bfi(0, S4, S2, 15, 1);
    int dst = in->sub == 0 ? S0 : AD;
    add_reg(1, 0, 0, S2, CTX, dst, 3);
    ldst(0, 8, S1, (Addr){.base = S2, .imm = offsetof(EngineCtx, mm)});
    // LDRH/STRH can use S4 as an addressing temporary.
    mov_reg(0, S1, S4);
    add_reg(1, 0, 0, S2, CTX, dst, 1);
    ldst(0, 2, S1, (Addr){.base = S2, .imm = offsetof(EngineCtx, fp_exp)});
    emit_clear_cached_bit(dst);
    emit_x87_arith_commit(in, false);
    region_count(offsetof(EngineCtx, stat_x87_fp80_mul));
    u32 *done = tr_cc;
    b_rel(0);
    patch_slow(&slow);
    call_monitor_flags(in, X87_REQUIRE_MASKED);
    patch_b(done);
}

static void pc53_update_residual(bool restore_sse) {
    movimm(S1, 1u << 25);
    logic_reg(0, 0, 1, S3, S3, S1); // clear C1
    fmov_x_d(S1, V_S1);
    lsl_imm(1, S2, S1, 1);
    u32 *exact = tr_cc;
    cbz(0, 1, S2, 0);
    if (restore_sse) {
        // With the guarded exponent ranges only the rounded operation can set
        // IXC. The residual operations are exact. Restore SSE's IXC only if
        // this operation set it for the first time.
        u32 *ixc_set = tr_cc;
        tbz(1, S4, 4, 0);
        E(0xd51b4420u | S4); // MSR FPSR
        patch_tbz_here(ixc_set);
    }
    movimm(S2, 1u << 21);
    logic_reg(0, 1, 0, S3, S3, S2); // sticky PE
    fmov_x_d(S2, V_S0);
    logic_reg(1, 2, 0, S2, S2, S1);
    lsr_imm(1, S2, S2, 63);
    bfi(0, S3, S2, 25, 1);
    patch_cbz_here(exact);
}

// A set host IXC makes the only possible floating-point status change a
// no-op. In that case the shorter hardware multiply/residual sequence can
// be used without an MSR. The integer path handles clear IXC or other FPCR.
static void pc53_multiply_dispatch(void) {
    SlowList integer_path = {0};
    E(0xd53b4420u | S4); // MRS FPSR
    add_tbz(&integer_path, 0, S4, 4);
    E(0xd53b4400u | S1); // MRS FPCR
    movimm(S5, (3u << 22) | (0x1fu << 8) | (1u << 15));
    logic_reg(0, 0, 0, S1, S1, S5);
    add_cbz(&integer_path, 1, 0, S1);

    fmul_d(V_S2, V_S0, V_S1);
    fmsub_d(V_S1, V_S0, V_S1, V_S2);
    fneg_d(V_S1, V_S1);
    E(0x1e604000u | V_S2 << 5 | V_S0); // FMOV
    pc53_update_residual(false);
    count_x87_with_scratch(offsetof(EngineCtx, stat_x87_pc53_mul_hw), S1);
    u32 *done = tr_cc;
    b_rel(0);
    patch_slow(&integer_path);
    pc53_multiply();
    count_x87_with_scratch(offsetof(EngineCtx, stat_x87_pc53_mul), S1);
    patch_b(done);
}

static void emit_checked_arithmetic(const Insn *in, int reg) {
    bool mem = !in->rm_reg, multiply = reg == 1;
    SlowList early = {0}, after_load = {0};
    ldst(1, 2, S1, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fcw)});
    ubfx(0, S2, S1, 8, 2);
    u32 *fp80 = NULL;
    if (multiply && !mem) {
        // S2 is the two-bit PC. PC=3 is the only value above PC=2.
        add_imm(0, 1, 0, S4, S2, 3);
        fp80 = tr_cc;
        cbz(0, 0, S4, 0);
    }
    // No guest memory access can precede a pending x87 exception or #NM.
    movimm(S2, 0x3f);
    logic_reg(0, 0, 1, S2, S2, S1);
    add_cbz(&early, 1, 0, S2);
    // Only PC=53, nearest can use the binary64 arithmetic below.
    // Software retains the wider exponent and obeys other PC/RC settings.
    ubfx(0, LR, S1, 8, 4);
    add_imm(0, 1, 0, LR, LR, 2);
    ldst(1, 8, S1, (Addr){.base = CTX, .imm = offsetof(EngineCtx, cr0)});
    add_tbz(&early, 1, S1, 2);
    add_tbz(&early, 1, S1, 3);
    ldst(1, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
    add_tbz(&early, 1, S3, 23);
    if (mem) {
        int ea = addr_reg(in);
        if (ea != AD)
            mov_reg(1, AD, ea);
        int width = in->sub == 4 ? 8 : in->sub == 6 ? 2 : 4;
        // Keep the raw operand in LR until all guards have passed.
        mov_reg(0, S2, LR);
        ldst(1, width, LR, (Addr){.base = AD});
    }
    SlowList *slow = mem ? &after_load : &early;
    add_cbz(slow, 1, 0, mem ? S2 : LR);
    if (!multiply) {
        E(0xd53b4400u | S1); // MRS FPCR
        movimm(S5, (3u << 22) | (0x1fu << 8) | (1u << 15));
        logic_reg(0, 0, 0, S1, S1, S5);
        add_cbz(slow, 1, 0, S1);
    }

    pc53_phys(S0, 0, slow);
    if (!mem)
        pc53_phys(AD, in->opc & 7, slow);
    pc53_load(S0, V_S0, multiply, slow);
    if (mem)
        pc53_memory_operand(in->sub, multiply, slow);
    else
        pc53_load(AD, V_S1, multiply, slow);
    if (multiply) {
        pc53_multiply_dispatch();
    } else {
        pc53_calculate(reg);
        pc53_update_residual(true);
    }

    emit_store_cached_d(V_S0, mem || in->sub == 0 ? S0 : AD);
    emit_x87_arith_commit(in, mem);
    if (!multiply)
        region_count(offsetof(EngineCtx, stat_x87_pc53_add));

    u32 *done = tr_cc;
    b_rel(0);
    patch_slow(&early);
    call_monitor_flags(in, X87_REQUIRE_MASKED);
    u32 *early_done = tr_cc;
    b_rel(0);
    if (mem) {
        patch_slow(&after_load);
        mov_reg(1, S0, LR);
        call_monitor_flags(in, X87_REQUIRE_MASKED);
    } else if (fp80) {
        patch_cbz_here(fp80);
        fp80_mul_register(in);
    }
    patch_b(done);
    patch_b(early_done);
}

static void emit_legacy_x87(const Insn *in) {
    if (in->rm_reg) {
        if (try_fast_reg(in))
            return;
        call_monitor(in);
        if (in->sub == 7 && in->opc == 0xE0)
            gpr_write(0, 2, false, S0);
        return;
    }
    int reg = (in->opc >> 3) & 7, kind = mem_kind(in->sub, reg);
    if (kind == NONE) {
        emit_stop(in->rip, "x87: reserved memory form");
        return;
    }
    E(0x4F00E400u | V_MEM); // movi v30.16b, #0: TS gives #NM ahead of any fault on the operand
    int r = addr_reg(in);
    if (r != AD)
        mov_reg(1, AD, r);
    Addr a = {.base = AD}, hi = {.base = AD, .imm = 8};
    if (in->sub == 3 && reg == 5) { // fld m80
        load_m80_fast(in, a, hi);
        return;
    }
    switch (kind) {
        case LOAD16:
            ldst(1, 2, S0, a);
            break;
        case LOAD32:
            ldst(1, 4, S0, a);
            break;
        case LOAD64:
            ldst(1, 8, S0, a);
            break;
        case LOAD80:
            ldst(1, 8, S0, a);
            ldst(1, 2, S1, hi);
            break;
        case AREA_READ:
        case AREA_WRITE: {
            int bytes = in->sub == 1 ? (in->pfx == 0x66 ? 14 : 28) : (in->pfx == 0x66 ? 94 : 108);
            Addr last = {.base = AD, .imm = bytes - 1};
            ldst(1, 1, S0, a);
            ldst(1, 1, S1, last);
            if (kind == AREA_WRITE) {
                ldst(0, 1, S0, a);
                ldst(0, 1, S1, last);
            }
            break;
        }
        default:
            break;
    }
    if ((in->sub == 1 || in->sub == 5) && reg == 0) {
        load_fast_fp(in, in->sub == 1);
        return;
    }
    if (in->sub == 3 && reg == 7) { // fstp m80
        store_m80_fast(in, a, hi);
        return;
    }
    if (in->sub == 1 && (reg == 5 || reg == 7)) { // fldcw / fnstcw
        fcw_fast(in, a, reg == 7);
        return;
    }
    if (in->sub == 5 && reg == 7) { // fnstsw m16
        SlowList sl = {.n = 0};
        ldst(1, 8, S1, (Addr){.base = CTX, .imm = offsetof(EngineCtx, cr0)});
        movimm(S5, 0xC);
        logic_reg(1, 0, 0, S1, S1, S5);
        add_cbz(&sl, 1, 1, S1);
        ldst(1, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
        lsr_imm(0, S0, S3, 16);
        ubfx(0, S1, S3, 0, 3);
        bfi(0, S0, S1, 11, 3);
        ldst(0, 2, S0, a);
        u32 *done = tr_cc;
        b_rel(0);
        patch_slow(&sl);
        call_monitor(in);
        ldst(0, 2, S0, a);
        ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
        patch_b(done);
        return;
    }
    if ((in->sub == 3 || in->sub == 7) && reg == 0) { // fild m32 / m16
        fild_int32_fast(in, in->sub == 7);
        return;
    }
    if ((in->sub == 3 || in->sub == 7) && (reg == 2 || reg == 3)) { // fist / fistp m32 / m16
        fist_int_fast(in, a, in->sub == 7, reg == 3);
        return;
    }
    if (in->sub == 7 && reg == 5) { // fild m64
        fild_m64_fast(in);
        return;
    }
    if (in->sub == 7 && reg == 7) { // fistp m64
        fistp_m64_fast(in, a);
        return;
    }
    if ((in->sub == 5 || in->sub == 1) && (reg == 2 || reg == 3)) { // fst / fstp m64 / m32
        store_fast_fp(in, a, in->sub == 1, reg == 3);
        return;
    }
    if (in->sub == 4 || in->sub == 0 || in->sub == 2 || in->sub == 6) { // DC m64, D8 m32, DA int32, DE int16
        int km = in->sub == 4 ? 0 : in->sub == 0 ? 1 : in->sub == 2 ? 2 : 3;
        arith_mem_fast(in, reg, km);
        return;
    }
    call_monitor(in);
    if (kind < STORE16)
        return;
    switch (kind) {
        case STORE16:
            ldst(0, 2, S0, a);
            break;
        case STORE32:
            ldst(0, 4, S0, a);
            break;
        case STORE64:
            ldst(0, 8, S0, a);
            break;
        case STORE80:
            ldst(0, 8, S0, a);
            ldst(0, 2, S1, hi);
            break;
        default:
            break;
    }
    ldst(0, 4, S3, (Addr){.base = CTX, .imm = offsetof(EngineCtx, fp_top)});
}

void emit_x87(const Insn *in) {
    int reg = in->opc >> 3 & 7;
    bool arithmetic = in->sub == 0 || in->sub == 4 || in->sub == 6 ||
                      (!in->rm_reg && in->sub == 2);
    if (arithmetic && (reg == 0 || reg == 1 || reg == 4 || reg == 5))
        emit_checked_arithmetic(in, reg);
    else
        emit_legacy_x87(in);
}
