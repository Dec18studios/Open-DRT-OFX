#pragma once
// AgxAlgorithm.h
// Pure-math core of the AgX view transform (6A Model choice index 5), a port
// of the upstream AgX DCTL.
//
// What it does, per pixel:
//   1. decode the input transfer to linear (6A input transfer list)
//   2. floor at the linear value of code 0 of that transfer
//   3. inset matrix (pulls the primaries in toward white, with hue flight)
//   4. encode to the working log curve
//   5. per channel sigmoid tonescale (toe and shoulder powers, pivot at the
//      working middle grey, which lands on display 0.18)
//   6. 2.2 power back to display linear
//   7. outset matrix (purity restore), then input primaries -> display primaries
//   8. display encode (power, PQ or HLG), clamped at 0
//   Log Encoded Output skips 5 to 8 and returns the result of step 4.
//
// GPU twins: metal/AgxMetal.mm (ground truth), opencl/AgxOpenCLKernels.cl,
// cuda/AgxCuda.cu. Each helper below has a line for line twin there.
//
// Port rules:
//   - Per pixel operation order follows the upstream transform() line for line.
//   - All gamut geometry (inset, rotation, line intersections, RGB->XYZ) runs
//     on the host in double in agx_precompute. The kernel only multiplies by
//     the three resolved row-major matrices. No atan2 on the device.
//   - Divisions by per-frame constants (1/sp, 1/tp, 1/display power) are
//     resolved on the host too, so fast math reciprocals cannot split the
//     backends.
//
// Deviations from upstream (each marked DEVIATION at its site):
//   agx_spowf(0, b) returns 0. Upstream sign(0)*pow(0, b) is NaN for b < 0,
//     which only happens in the tonescale constants at Working Middle Grey 1.
//   agx_lin2log Kraken: x <= 0 maps straight to the -10 stop floor. Upstream
//     takes log2 of x <= 0 (-inf or NaN) and relies on the clamp, which fast
//     math does not promise to honour for NaN.
//   Display encode clamps at 0 BEFORE the power. Upstream does pow first and
//     max(0) after, which turns pow(negative) NaN into 0 on CUDA; clamping
//     first gives the same 0 without leaning on NaN handling.
//   PQ and HLG (6A extras, upstream has Linear, 2.2 and 2.4 only): display
//     linear 1.0 is put at 100 nits, like the siblings at their default peak.
//   Line intersections that are parallel (no solution) fall back to the
//     unrotated primary. Upstream divides by zero there.

#include "../../../shared/LookDevPlatform.h"
#include "TesseractAlgorithm.h"
#include "AgxParams.h"

#ifndef AGX_LOG10F
  #if defined(__CUDACC__)
    #define AGX_LOG10F(x) log10f((float)(x))
  #elif defined(__METAL_VERSION__)
    #define AGX_LOG10F(x) log10((float)(x))
  #else
    #define AGX_LOG10F(x) std::log10((float)(x))
  #endif
#endif

// Sign preserving power. DEVIATION at a == 0 (see header).
LDT_FUNC float agx_spowf(float a, float b) {
    return a > 0.0f ? _powf(a, b) : (a < 0.0f ? -_powf(-a, b) : 0.0f);
}

// Working log encodings, upstream combo order (see AgxParams.h).
LDT_FUNC float agx_lin2log(float x, int c) {
    if (c == 1) {        // ACEScct
        return x > 0.0078125f ? (_log2f(x) + 9.72f)/17.52f : 10.5402377416545f*x + 0.0729055341958355f;
    } else if (c == 2) { // LogC3
        return x > 0.010591f ? 0.24719f*AGX_LOG10F(5.555556f*x + 0.052272f) + 0.385537f : 5.367655f*x + 0.092809f;
    } else if (c == 3) { // LogC4
        const float a = (262144.0f - 16.0f)/117.45f;
        const float b = (1023.0f - 95.0f)/1023.0f;
        const float cc = 95.0f/1023.0f;
        const float t = (_exp2f(14.0f*(-cc/b) + 6.0f) - 64.0f)/a;
        const float s = (7.0f*0.69314718056f*_exp2f(7.0f - 14.0f*cc/b))/(a*b);
        return x >= t ? ((_log2f(a*x + 64.0f) - 6.0f)/14.0f)*b + cc : (x - t)/s;
    } else if (c == 4) { // Log3G10
        return x > -0.01f ? 0.224282f*AGX_LOG10F(((x + 0.01f)*155.975327f) + 1.0f) : (x + 0.01f)*15.1927f;
    } else if (c == 5) { // S-Log3
        return x >= 0.01125f ? (420.0f + AGX_LOG10F((x + 0.01f)/(0.18f + 0.01f))*261.5f)/1023.0f : (x*(171.2102946929f - 95.0f)/0.01125f + 95.0f)/1023.0f;
    } else if (c == 6) { // BMD Film Gen5
        return x < 0.005f ? x*8.283605932402494f : 0.08692876065491224f*_log2f(x + 0.005494072432257808f) + 0.5300133392291939f;
    } else if (c == 7) { // Canon Log3
        const float v = x/0.9f;
        return v < -0.014f ? -0.36726845f*AGX_LOG10F(1.0f - 14.98325f*v) + 0.12783901f
             : (v <= 0.014f ? 1.9754798f*v + 0.12512219f
                            : 0.36726845f*AGX_LOG10F(14.98325f*v + 1.0f) + 0.12240537f);
    } else if (c == 8) { // DaVinci Intermediate
        return x <= 0.00262409f ? x*10.44426855f : (_log2f(x + 0.0075f) + 7.0f)*0.07329248f;
    } else if (c == 9) { // T-Log
        return x < 0.0f ? 16.18437649f*x + 0.075f : _logf(x + 0.00570482f)*0.09232903f + 0.55201266f;
    } else if (c == 10) { // AgX Log (Kraken): -10 to +6.5 stops around 0.18
        // DEVIATION: x <= 0 goes straight to the floor (see header).
        float v = x > 0.0f ? _log2f(x/0.18f) : -10.0f;
        v = _fminf(_fmaxf(v, -10.0f), 6.5f);
        return (v + 10.0f)/16.5f;
    }
    return x;            // 0 Linear
}

// Upstream tonescale(in, sp, tp, slope, px, py, 1, 0) with ss and ts resolved
// on the host. Only the branch that is kept gets evaluated, so the other
// branch cannot raise a negative base to a power.
LDT_FUNC float agx_tonescale(float x, float px, float slope, float sp, float tp,
                             float inv_sp, float inv_tp, float ss, float ts, float py) {
    if (x >= px) {
        const float ms = slope*(x - px)/ss;
        const float fs = ms/agx_spowf(1.0f + agx_spowf(ms, sp), inv_sp);
        return ss*fs + py;
    }
    const float mr = (slope*(x - px))/-ts;
    const float ft = mr/agx_spowf(1.0f + agx_spowf(mr, tp), inv_tp);
    return -ts*ft + py;
}

// Display encode. DEVIATION: clamp at 0 first (see header).
LDT_FUNC float agx_encode_pow(float x, float inv_p) {
    return x > 0.0f ? _powf(x, inv_p) : 0.0f;
}

LDT_FUNC float3 agx_processPixel(float3 rgb_in, const AgxParams* p) {
    float3 rgb = tess_linearize(rgb_in, p->in_oetf);
    const float fl = p->lin_floor;
    rgb = make_float3(_fmaxf(rgb.x, fl), _fmaxf(rgb.y, fl), _fmaxf(rgb.z, fl));
    rgb = tess_vdot9(p->insetmat, rgb);
    rgb = make_float3(agx_lin2log(rgb.x, p->in_curve),
                      agx_lin2log(rgb.y, p->in_curve),
                      agx_lin2log(rgb.z, p->in_curve));
    if (p->logoutput != 0) return rgb;

    rgb = make_float3(
        agx_tonescale(rgb.x, p->wmg, p->slope, p->sp, p->tp, p->inv_sp, p->inv_tp, p->ts_ss, p->ts_ts, p->ts_py),
        agx_tonescale(rgb.y, p->wmg, p->slope, p->sp, p->tp, p->inv_sp, p->inv_tp, p->ts_ss, p->ts_ts, p->ts_py),
        agx_tonescale(rgb.z, p->wmg, p->slope, p->sp, p->tp, p->inv_sp, p->inv_tp, p->ts_ss, p->ts_ts, p->ts_py));

    rgb = make_float3(agx_spowf(rgb.x, 2.2f), agx_spowf(rgb.y, 2.2f), agx_spowf(rgb.z, 2.2f));
    rgb = tess_vdot9(p->outsetmat, rgb);
    rgb = tess_vdot9(p->in_to_out, rgb);

    const int eotf = p->eotf;
    if (eotf >= 1 && eotf <= 3) {
        rgb = make_float3(agx_encode_pow(rgb.x, p->enc_inv_p),
                          agx_encode_pow(rgb.y, p->enc_inv_p),
                          agx_encode_pow(rgb.z, p->enc_inv_p));
    } else {
        rgb = make_float3(_fmaxf(rgb.x, 0.0f), _fmaxf(rgb.y, 0.0f), _fmaxf(rgb.z, 0.0f));
        if (eotf == 4) {
            rgb = odt_eotf_pq(rgb*p->ds, 1);
        } else if (eotf == 5) {
            rgb = tess_eotf_hlg(rgb*p->ds, 1);
        }
    }
    return rgb;
}

// ================================================================================
// Host-only: defaults, geometry, precompute
// ================================================================================
#if !defined(__CUDACC__) && !defined(__METAL_VERSION__)

#include <cmath>

struct AgxXY { double x, y; };
struct AgxChroma { AgxXY r, g, b, w; };

LDT_HOST inline void agx_defaults(AgxParams* p) {
    p->in_gamut = 15;
    p->in_oetf = 4;
    p->in_curve = 2;
    p->logoutput = 0;
    p->display_gamut = 0;
    p->eotf = 1;
    p->rc = 0.25f; p->gc = 0.25f; p->bc = 0.25f;
    p->ored = 4.0f; p->og = -0.5f; p->ob = -4.0f;
    p->r_restore = 0.25f; p->g_restore = 0.25f; p->b_restore = 0.25f;
    p->tp = 1.45f;
    p->sp = 1.5f;
    p->slope = 2.4f;
    p->wmg = 0.391f;
    for (int i = 0; i < 9; ++i) { p->insetmat[i] = 0.0f; p->outsetmat[i] = 0.0f; p->in_to_out[i] = 0.0f; }
    p->ts_ss = p->ts_ts = p->ts_py = 0.0f;
    p->inv_sp = p->inv_tp = 1.0f;
    p->enc_inv_p = 1.0f;
    p->ds = 1.0f;
    p->lin_floor = 0.0f;
}

// ---- 3x3 double helpers, row-major ---------------------------------------------
LDT_HOST inline void agx_mul33(const double a[9], const double b[9], double o[9]) {
    double t[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            t[r*3 + c] = a[r*3 + 0]*b[0*3 + c] + a[r*3 + 1]*b[1*3 + c] + a[r*3 + 2]*b[2*3 + c];
    for (int i = 0; i < 9; ++i) o[i] = t[i];
}

LDT_HOST inline bool agx_inv33(const double m[9], double o[9]) {
    const double c00 = m[4]*m[8] - m[5]*m[7];
    const double c01 = m[5]*m[6] - m[3]*m[8];
    const double c02 = m[3]*m[7] - m[4]*m[6];
    const double d = m[0]*c00 + m[1]*c01 + m[2]*c02;
    if (!(std::fabs(d) > 1e-300)) return false;
    const double id = 1.0/d;
    o[0] = c00*id; o[1] = (m[2]*m[7] - m[1]*m[8])*id; o[2] = (m[1]*m[5] - m[2]*m[4])*id;
    o[3] = c01*id; o[4] = (m[0]*m[8] - m[2]*m[6])*id; o[5] = (m[2]*m[3] - m[0]*m[5])*id;
    o[6] = c02*id; o[7] = (m[1]*m[6] - m[0]*m[7])*id; o[8] = (m[0]*m[4] - m[1]*m[3])*id;
    return true;
}

// RGB -> XYZ from chromaticities. Columns are (x, y, 1-x-y) scaled so RGB 1,1,1
// lands on the white. Same matrix as the upstream form with columns
// (x/y, 1, z/y), but it stays finite for a primary with y = 0 (XYZ input).
LDT_HOST inline void agx_rgb_to_xyz(const AgxChroma& c, double M[9]) {
    const double C[9] = {
        c.r.x,               c.g.x,               c.b.x,
        c.r.y,               c.g.y,               c.b.y,
        1.0 - c.r.x - c.r.y, 1.0 - c.g.x - c.g.y, 1.0 - c.b.x - c.b.y };
    const double W[3] = { c.w.x/c.w.y, 1.0, (1.0 - c.w.x - c.w.y)/c.w.y };
    double Ci[9];
    if (!agx_inv33(C, Ci)) { for (int i = 0; i < 9; ++i) M[i] = (i % 4 == 0) ? 1.0 : 0.0; return; }
    double s[3];
    for (int r = 0; r < 3; ++r) s[r] = Ci[r*3 + 0]*W[0] + Ci[r*3 + 1]*W[1] + Ci[r*3 + 2]*W[2];
    for (int r = 0; r < 3; ++r)
        for (int col = 0; col < 3; ++col) M[r*3 + col] = C[r*3 + col]*s[col];
}

// Upstream RGBtoRGB(N, M): N primaries -> XYZ -> M primaries. No adaptation.
LDT_HOST inline void agx_rgb_to_rgb(const AgxChroma& n, const AgxChroma& m, double o[9]) {
    double a[9], b[9], bi[9];
    agx_rgb_to_xyz(n, a);
    agx_rgb_to_xyz(m, b);
    if (!agx_inv33(b, bi)) { for (int i = 0; i < 9; ++i) o[i] = (i % 4 == 0) ? 1.0 : 0.0; return; }
    agx_mul33(bi, a, o);
}

// Primary moved about the white: w + (p - w)*s.
LDT_HOST inline AgxXY agx_scale_about(AgxXY p, AgxXY w, double s) {
    AgxXY o; o.x = w.x + (p.x - w.x)*s; o.y = w.y + (p.y - w.y)*s; return o;
}

// Primary rotated about the white by deg degrees (polar form, as upstream).
LDT_HOST inline AgxXY agx_rotate_about(AgxXY p, AgxXY w, double deg) {
    const double dx = p.x - w.x, dy = p.y - w.y;
    const double r = std::sqrt(dx*dx + dy*dy);
    const double a = std::atan2(dy, dx) + deg*(3.14159265358979323846/180.0);
    AgxXY o; o.x = w.x + r*std::cos(a); o.y = w.y + r*std::sin(a); return o;
}

// Where the line through p and w crosses the line through e1 and e2. Same
// point as the upstream slope / intercept form, but vertical lines work.
// Parallel lines fall back to `fallback` (DEVIATION, see header).
LDT_HOST inline AgxXY agx_intersect(AgxXY p, AgxXY w, AgxXY e1, AgxXY e2, AgxXY fallback) {
    const double dx = w.x - p.x, dy = w.y - p.y;
    const double ex = e2.x - e1.x, ey = e2.y - e1.y;
    const double den = dx*ey - dy*ex;
    if (!(std::fabs(den) > 1e-12)) return fallback;
    const double t = ((e1.x - p.x)*ey - (e1.y - p.y)*ex)/den;
    AgxXY o; o.x = p.x + t*dx; o.y = p.y + t*dy; return o;
}

// Upstream InsetPrimaries(N, cpr, cpg, cpb, ored, og, ob).
LDT_HOST inline AgxChroma agx_inset_primaries(const AgxChroma& n, double cpr, double cpg, double cpb,
                                              double ored, double og, double ob) {
    const AgxXY w = n.w;
    // scaled x2 about white, then rotated
    const AgxXY rr = agx_rotate_about(agx_scale_about(n.r, w, 2.0), w, ored);
    const AgxXY gg = agx_rotate_about(agx_scale_about(n.g, w, 2.0), w, og);
    const AgxXY bb = agx_rotate_about(agx_scale_about(n.b, w, 2.0), w, ob);
    // upstream Polygon edges: red = R-G, green = R-B, blue = B-G
    AgxChroma o = n;
    if (ored > 0.0) o.r = agx_intersect(rr, w, n.r, n.g, n.r);
    else            o.r = agx_intersect(rr, w, n.r, n.b, n.r);
    if (og > 0.0)   o.g = agx_intersect(gg, w, n.b, n.g, n.g);
    else            o.g = agx_intersect(gg, w, n.r, n.g, n.g);
    if (ob > 0.0)   o.b = agx_intersect(bb, w, n.r, n.b, n.b);
    else            o.b = agx_intersect(bb, w, n.b, n.g, n.b);
    o.r = agx_scale_about(o.r, w, 1.0 - cpr);
    o.g = agx_scale_about(o.g, w, 1.0 - cpg);
    o.b = agx_scale_about(o.b, w, 1.0 - cpb);
    return o;
}

// Input primaries for a 6A input gamut: each column of the 6A gamut -> XYZ
// matrix normalised to xy. The white is D65 for every gamut, the same choice
// upstream makes (it moves its ACES and P3 D60 whites to D65), so R = G = B
// always renders neutral.
LDT_HOST inline AgxChroma agx_input_chroma(int in_gamut) {
    float m[9];
    tess_input_matrix(in_gamut, m);
    AgxXY xy[3];
    for (int col = 0; col < 3; ++col) {
        const double X = m[0*3 + col], Y = m[1*3 + col], Z = m[2*3 + col];
        const double s = X + Y + Z;
        xy[col].x = s != 0.0 ? X/s : 0.3127;
        xy[col].y = s != 0.0 ? Y/s : 0.3290;
    }
    AgxChroma c;
    c.r = xy[0]; c.g = xy[1]; c.b = xy[2];
    c.w.x = 0.3127; c.w.y = 0.3290;
    return c;
}

LDT_HOST inline AgxChroma agx_display_chroma(int display_gamut) {
    AgxChroma c;
    c.w.x = 0.3127; c.w.y = 0.3290;
    if (display_gamut == 1) {        // P3 D65
        c.r.x = 0.680; c.r.y = 0.320; c.g.x = 0.265; c.g.y = 0.690; c.b.x = 0.150; c.b.y = 0.060;
    } else if (display_gamut == 2) { // Rec.2020
        c.r.x = 0.708; c.r.y = 0.292; c.g.x = 0.170; c.g.y = 0.797; c.b.x = 0.131; c.b.y = 0.046;
    } else {                         // Rec.709
        c.r.x = 0.640; c.r.y = 0.330; c.g.x = 0.300; c.g.y = 0.600; c.b.x = 0.150; c.b.y = 0.060;
    }
    return c;
}

// Sign preserving power in double, upstream spowf except at 0 (returns 0).
LDT_HOST inline double agx_spow_d(double a, double b) {
    return a > 0.0 ? std::pow(a, b) : (a < 0.0 ? -std::pow(-a, b) : 0.0);
}

LDT_HOST inline void agx_store9(const double m[9], float o[9]) {
    for (int i = 0; i < 9; ++i) o[i] = (float)m[i];
}

LDT_HOST inline void agx_precompute(AgxParams* p) {
    const AgxChroma in = agx_input_chroma(p->in_gamut);
    const AgxChroma out = agx_display_chroma(p->display_gamut);

    const AgxChroma inset = agx_inset_primaries(in, p->rc, p->gc, p->bc, p->ored, p->og, p->ob);
    const AgxChroma outset = agx_inset_primaries(in, p->r_restore, p->g_restore, p->b_restore,
                                                 p->ored, p->og, p->ob);
    double m[9];
    agx_rgb_to_rgb(inset, in, m);  agx_store9(m, p->insetmat);
    agx_rgb_to_rgb(in, outset, m); agx_store9(m, p->outsetmat);
    agx_rgb_to_rgb(in, out, m);    agx_store9(m, p->in_to_out);

    // tonescale constants (upstream tonescale with s0 = 1, t0 = 0)
    const double sp = p->sp, tp = p->tp, sl = p->slope, px = p->wmg;
    const double py = std::pow(0.18, 1.0/2.2);
    const double ss = agx_spow_d((agx_spow_d(sl*((1.0 - px)/(1.0 - py)), sp) - 1.0)*agx_spow_d(sl*(1.0 - px), -sp), -1.0/sp);
    const double ts = agx_spow_d((agx_spow_d(sl*(px/py), tp) - 1.0)*agx_spow_d(sl*px, -tp), -1.0/tp);
    p->ts_ss = (float)ss;
    p->ts_ts = (float)ts;
    p->ts_py = (float)py;
    p->inv_sp = (float)(1.0/sp);
    p->inv_tp = (float)(1.0/tp);

    const int eotf = p->eotf;
    p->enc_inv_p = (eotf >= 1 && eotf <= 3) ? (float)(1.0/(2.0 + 0.2*eotf)) : 1.0f;
    p->ds = eotf == 4 ? 0.01f : eotf == 5 ? 0.1f : 1.0f;

    p->lin_floor = tess_linearize(make_float3(0.0f, 0.0f, 0.0f), p->in_oetf).x;
}

#endif // host only
