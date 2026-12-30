#pragma once
// AgxParams.h
// Plain parameter block for the AgX view transform core (AgxAlgorithm.h),
// a port of the upstream AgX DCTL (camera log in, display out).
//
// Layout rules (same as TesseractParams.h): int and float only, both 4 bytes,
// no float3 members, 3x3 matrices stored as 9 row-major floats (m[r*3+c]) so
// the Metal, OpenCL and CUDA twins of this struct are byte identical to the
// host one.
//
// Two groups of fields:
//   1. UI fields: one per upstream slider, checkbox or combo, plus the 6A
//      input gamut and input transfer indices. agx_defaults fills the
//      upstream defaults.
//   2. Resolved fields: matrices and scalars written ONLY by agx_precompute
//      on the host (geometry in double, stored as float). The kernel reads
//      them and never does any gamut geometry itself.
//
// Index conventions:
//   in_gamut      : 6A input gamut (see TesseractParams.h)
//   in_oetf       : 6A input transfer (see TesseractParams.h)
//   in_curve      : upstream "Working Log Encoding" combo, upstream order:
//                   0 Linear, 1 ACEScct, 2 LogC3, 3 LogC4, 4 Log3G10,
//                   5 S-Log3, 6 BMD Film Gen5, 7 Canon Log3,
//                   8 DaVinci Intermediate, 9 T-Log, 10 AgX Log (Kraken)
//   display_gamut : 0 Rec709, 1 P3D65, 2 Rec2020
//   eotf          : 0 Linear, 1 2.2 power, 2 2.4 power, 3 2.6 power, 4 PQ, 5 HLG

#include "../../../shared/LookDevPlatform.h"

typedef struct AgxParams {
    // ---- UI: selection ------------------------------------------------------
    int   in_gamut;        // shared 6A Input Gamut, default 15 (DWG)
    int   in_oetf;         // 6A index, default 4 (LogC3, the upstream default)
    int   in_curve;        // working log, default 2 (LogC3)
    int   logoutput;       // checkbox, default 0
    int   display_gamut;   // default 0 (Rec709)
    int   eotf;            // default 1 (2.2 power, the upstream default)

    // ---- UI: attenuation, hue flight, purity -----------------------------------
    float rc;              // 0.25 [0.001, 0.999]
    float gc;
    float bc;
    float ored;            // 4.0  [-25, 25] degrees
    float og;              // -0.5
    float ob;              // -4.0
    float r_restore;       // 0.25 [-5, 0.999]
    float g_restore;
    float b_restore;

    // ---- UI: tonescale --------------------------------------------------------
    float tp;              // 1.45 [0.05, 10]
    float sp;              // 1.5  [0.05, 10]
    float slope;           // 2.4  [0.001, 5]
    float wmg;             // 0.391 [0.01, 2]

    // ---- Resolved by agx_precompute (host only) ------------------------------
    float insetmat[9];     // row-major, inset primaries -> input primaries
    float outsetmat[9];    // row-major, input primaries -> outset primaries
    float in_to_out[9];    // row-major, input primaries -> display primaries
    float ts_ss;           // shoulder scale (upstream tonescale ss, s0 = 1)
    float ts_ts;           // toe scale (upstream tonescale ts, t0 = 0)
    float ts_py;           // pivot y = 0.18^(1/2.2)
    float inv_sp;          // 1/sp
    float inv_tp;          // 1/tp
    float enc_inv_p;       // 1/(2 + eotf*0.2) for the power EOTFs
    float ds;              // PQ / HLG scale (100 nit peak)
    float lin_floor;       // linearized code value 0 of the input transfer
} AgxParams;

// 6 ints + 13 UI floats + 27 matrix floats + 8 resolved floats = 54
static_assert(sizeof(AgxParams) == 54 * 4, "AgxParams layout changed; update the GPU twins");
