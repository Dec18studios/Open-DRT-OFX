#pragma once
// AgxHostTable.h - host side parameter table for the AgX view transform
// (Model choice index 5). OFX free, so the host self test in
// harness/opendrt_models/ can include it directly.
//
// Every control is a plain slider, checkbox or combo, one per control in the
// upstream AgX DCTL, and the kernel params are built from those values alone
// (agx_build). Defaults are the upstream defaults.
//
// Values travel as one double per descriptor (the OFX value type). Float
// fields round trip float -> double -> float exactly.
//
// Input Transfer Function: the combo shows the same 8 camera log entries as
// Tesseract. The params struct holds the 6A index (see core/TesseractParams.h),
// so agx_params_from_values maps UI -> 6A and agx_values_from_params maps
// back. Default is Arri LogC3, the upstream default.
//
// Not exposed:
//   in_gamut   shared with the other models (Input Gamut), passed to
//              agx_build by the caller

#include <cmath>
#include <cstddef>
#include <cstring>
#include "core/AgxParams.h"
#include "core/AgxAlgorithm.h"

enum AgxKind { AGX_DOUBLE = 0, AGX_BOOL = 1, AGX_CHOICE = 2 };

// Group slots. AGX_G_INPUT is the shared Input group of the plugin.
enum AgxGroup {
    AGX_G_INPUT = 0,
    AGX_G_ATTEN,
    AGX_G_PURITY,
    AGX_G_TONESCALE,
    AGX_G_DISPLAY,
    AGX_G_COUNT
};

struct AgxGroupInfo { const char* name; const char* label; bool open; };
static const AgxGroupInfo kAgxGroups[AGX_G_COUNT] = {
    { "InputGroup",        "Input & Output Settings",    false }, // existing group, not defined here
    { "AgxGroupAtten",     "Attenuation and Hue Flight", true  },
    { "AgxGroupPurity",    "Purity",                     false },
    { "AgxGroupTonescale", "Tonescale",                  false },
    { "AgxGroupDisplay",   "Display",                    false },
};

struct AgxDesc {
    const char* name;      // OFX param id
    const char* label;
    const char* hint;
    int         group;     // AgxGroup
    int         kind;      // AgxKind; DOUBLE = float field, BOOL/CHOICE = int field
    double      mn, mx, inc;
    size_t      off;       // offsetof(AgxParams, field)
    const char* const* opts;
    int         nopts;
};

static const char* const kAgxInOetfLabels[8] = {
    "Linear", "Davinci Intermediate", "Filmlight T-Log", "Arri LogC3",
    "Arri LogC4", "Panasonic V-Log", "Sony S-Log3", "Fuji F-Log"
};
// UI input transfer index -> 6A in_oetf index.
static const int kAgxInOetfTo6A[8] = { 0, 1, 2, 4, 5, 7, 8, 10 };
// Working log combo, upstream order (matches agx_lin2log).
static const char* const kAgxCurveLabels[11] = {
    "Linear", "ACEScct", "Arri LogC3", "Arri LogC4", "Red Log3G10",
    "Sony S-Log3", "BMD Film Gen5", "Canon Log3", "Davinci Intermediate",
    "Filmlight T-Log", "AgX Log (Kraken)"
};
static const char* const kAgxDisplayGamutLabels[3] = { "Rec.709", "P3 D65", "Rec.2020" };
static const char* const kAgxEotfLabels[6] = {
    "Linear", "2.2 Power - sRGB Display", "2.4 Power - Rec .1886",
    "2.6 Power - DCI", "ST 2084 PQ", "HLG"
};

#define AGX_OFF(f) offsetof(AgxParams, f)
#define AGX_D(id, lab, hint, g, mn, mx, inc, f) \
    { "agx_" id, lab, hint, g, AGX_DOUBLE, mn, mx, inc, AGX_OFF(f), 0, 0 }
#define AGX_B(id, lab, hint, g, f) \
    { "agx_" id, lab, hint, g, AGX_BOOL, 0.0, 1.0, 1.0, AGX_OFF(f), 0, 0 }
#define AGX_C(id, lab, hint, g, f, opts, n) \
    { "agx_" id, lab, hint, g, AGX_CHOICE, 0.0, (double)((n) - 1), 1.0, AGX_OFF(f), opts, n }

// Definition (and UI) order. Index constants below must follow this table.
static const AgxDesc kAgxDesc[] = {
    // Input (shared Input group)
    AGX_C("in_oetf", "In Transfer Function", "How the incoming footage is encoded. AgX decodes it to linear before anything else.", AGX_G_INPUT, in_oetf, kAgxInOetfLabels, 8),

    // Attenuation and hue flight
    AGX_D("rc", "Red Attenuation Rate",   "How far the red primary gets pulled in toward white before the tonescale. More means bright reds bleach to white sooner.",     AGX_G_ATTEN, 0.001, 0.999, 0.001, rc),
    AGX_D("gc", "Green Attenuation Rate", "How far the green primary gets pulled in toward white before the tonescale. More means bright greens bleach to white sooner.", AGX_G_ATTEN, 0.001, 0.999, 0.001, gc),
    AGX_D("bc", "Blue Attenuation Rate",  "How far the blue primary gets pulled in toward white before the tonescale. More means bright blues bleach to white sooner.",   AGX_G_ATTEN, 0.001, 0.999, 0.001, bc),
    AGX_D("ored", "Red Hue Flight",   "Turns the red primary, in degrees, before it gets pulled in. This sets which way bright reds drift as they head to white.",     AGX_G_ATTEN, -25.0, 25.0, 0.5, ored),
    AGX_D("og",   "Green Hue Flight", "Turns the green primary, in degrees, before it gets pulled in. This sets which way bright greens drift as they head to white.", AGX_G_ATTEN, -25.0, 25.0, 0.5, og),
    AGX_D("ob",   "Blue Hue Flight",  "Turns the blue primary, in degrees, before it gets pulled in. This sets which way bright blues drift as they head to white.",   AGX_G_ATTEN, -25.0, 25.0, 0.5, ob),

    // Purity
    AGX_D("r_restore", "Red Purity",   "Pushes red back out after the tonescale. Set it equal to the attenuation rate to undo the pull in fully, lower for softer color.",   AGX_G_PURITY, -5.0, 0.999, 0.1, r_restore),
    AGX_D("g_restore", "Green Purity", "Pushes green back out after the tonescale. Set it equal to the attenuation rate to undo the pull in fully, lower for softer color.", AGX_G_PURITY, -5.0, 0.999, 0.1, g_restore),
    AGX_D("b_restore", "Blue Purity",  "Pushes blue back out after the tonescale. Set it equal to the attenuation rate to undo the pull in fully, lower for softer color.",  AGX_G_PURITY, -5.0, 0.999, 0.1, b_restore),

    // Tonescale
    AGX_D("tp",    "Toe Contrast Power",      "How sharply the shadows roll off into black. Higher gives a harder toe.",          AGX_G_TONESCALE, 0.05, 10.0, 0.1, tp),
    AGX_D("sp",    "Shoulder Contrast Power", "How sharply the highlights roll off into white. Higher gives a harder shoulder.",   AGX_G_TONESCALE, 0.05, 10.0, 0.1, sp),
    AGX_D("slope", "General Contrast Power",  "Overall contrast through the middle of the curve.",                                AGX_G_TONESCALE, 0.001, 5.0, 0.1, slope),
    AGX_C("in_curve", "Working Log Encoding", "The log curve the tonescale works in. Change Working Middle Grey to match when you switch it.", AGX_G_TONESCALE, in_curve, kAgxCurveLabels, 11),
    AGX_D("wmg",   "Working Middle Grey",     "Where scene middle grey sits on the working log curve. This point lands on display middle grey. LogC3 puts 0.18 at about 0.391.", AGX_G_TONESCALE, 0.01, 2.0, 0.01, wmg),

    // Display
    AGX_C("display_gamut", "Display Gamut", "The display primaries to output.", AGX_G_DISPLAY, display_gamut, kAgxDisplayGamutLabels, 3),
    AGX_C("eotf", "Display EOTF", "The display transfer function to encode for. PQ and HLG put display white at 100 nits.", AGX_G_DISPLAY, eotf, kAgxEotfLabels, 6),
    AGX_B("logoutput", "Log Encoded Output", "Skips the tonescale and display encode and outputs the working log image, still in the input primaries.", AGX_G_DISPLAY, logoutput),
};

#undef AGX_D
#undef AGX_B
#undef AGX_C

static const int AGX_NDESC = (int)(sizeof(kAgxDesc) / sizeof(kAgxDesc[0]));

// Index constants into kAgxDesc (checked by the self test).
enum {
    AGX_I_IN_OETF = 0,
    AGX_I_RC = 1,
    AGX_I_IN_CURVE = 13,
    AGX_I_WMG = 14,
    AGX_I_DISPLAY_GAMUT = 15,
    AGX_I_EOTF = 16,
    AGX_I_LOGOUTPUT = 17
};

static inline bool agx_is_int_kind(int kind) { return kind != AGX_DOUBLE; }

static inline int agx_clamp_index(int i, int n) { return (i >= 0 && i < n) ? i : 0; }

// 6A in_oetf index -> UI index (0 for the 6A extras, which the UI does not offer).
static inline int agx_in_oetf_to_ui(int v6a) {
    for (int i = 0; i < 8; ++i) if (kAgxInOetfTo6A[i] == v6a) return i;
    return 0;
}

static inline void agx_params_from_values(const double* v, AgxParams* P) {
    unsigned char* base = reinterpret_cast<unsigned char*>(P);
    for (int i = 0; i < AGX_NDESC; ++i) {
        const AgxDesc& d = kAgxDesc[i];
        if (agx_is_int_kind(d.kind)) {
            int iv = (int)std::lround(v[i]);
            if (i == AGX_I_IN_OETF) iv = kAgxInOetfTo6A[agx_clamp_index(iv, 8)];
            else if (d.kind == AGX_CHOICE) iv = agx_clamp_index(iv, d.nopts);
            else iv = iv != 0 ? 1 : 0;
            std::memcpy(base + d.off, &iv, sizeof(int));
        } else {
            const float fv = (float)v[i];
            std::memcpy(base + d.off, &fv, sizeof(float));
        }
    }
}

static inline void agx_values_from_params(const AgxParams* P, double* v) {
    const unsigned char* base = reinterpret_cast<const unsigned char*>(P);
    for (int i = 0; i < AGX_NDESC; ++i) {
        const AgxDesc& d = kAgxDesc[i];
        if (agx_is_int_kind(d.kind)) {
            int iv = 0;
            std::memcpy(&iv, base + d.off, sizeof(int));
            if (i == AGX_I_IN_OETF) iv = agx_in_oetf_to_ui(iv);
            v[i] = (double)iv;
        } else {
            float fv = 0.0f;
            std::memcpy(&fv, base + d.off, sizeof(float));
            v[i] = (double)fv;
        }
    }
}

// Describe time defaults: exactly agx_defaults, read through the table.
static inline void agx_default_values(double* v) {
    AgxParams P;
    agx_defaults(&P);
    agx_values_from_params(&P, v);
}

// Build the kernel params from the control values plus the shared Input
// Gamut, then run the precompute.
static inline void agx_build(const double* v, int in_gamut, AgxParams* P) {
    agx_defaults(P);
    agx_params_from_values(v, P);
    P->in_gamut = in_gamut;
    agx_precompute(P);
}
