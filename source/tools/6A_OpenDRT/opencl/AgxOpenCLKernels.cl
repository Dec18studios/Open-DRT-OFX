// AgxOpenCLKernels.cl
// OpenCL C 1.2 kernel for the AgX view transform (6A Model 5).
//
// A hand port of the MSL kernel string in tools/6A_OpenDRT/metal/AgxMetal.mm
// (kernel AgxKernel), which is the twin of core/AgxAlgorithm.h. Metal is
// ground truth: every helper below matches its MSL original line for line.
// When the MSL changes, change this file in the same commit.
//
// Kernel contract (the host binds exactly these four args):
//   arg 0  __constant AgxParams* p_Params
//   arg 1  __global const float4* p_Input
//   arg 2  __global float4*       p_Output
//   arg 3  __constant int4*       p_Dims   = {srcPitch, dstPitch, w, h}
//          (pitches in float4 units, so rowBytes / 16)
// Out of range work items return. Alpha passes through.
//
// Params layout: AgxParams below mirrors core/AgxParams.h field for field,
// ints and floats only (216 bytes). The host static_asserts the size and the
// typedef check below fails to compile if the twin drifts. The caller has
// already run agx_precompute.
//
// Port notes: constant -> __constant; make_float3 -> vector literal;
// TESS_EXP10F -> exp10 and AGX_LOG10F -> log10 (OpenCL C 1.2 builtins, same
// as the MSL twin).

#define LDT_FUNC static inline

#define _powf(x,y)       pow((float)(x),(float)(y))
#define _exp2f(x)        exp2((float)(x))
#define _expf(x)         exp((float)(x))
#define _logf(x)         log((float)(x))
#define _log2f(x)        log2((float)(x))
#define _fmaxf(x,y)      fmax((float)(x),(float)(y))
#define _fminf(x,y)      fmin((float)(x),(float)(y))
#define _sqrtf(x)        sqrt((float)(x))
#define make_float3(a,b,c) ((float3)((a),(b),(c)))
#define TESS_EXP10F(x)   exp10((float)(x))
#define AGX_LOG10F(x)    log10((float)(x))

// Byte identical twin of AgxParams (core/AgxParams.h), 216 bytes.
typedef struct AgxParams {
    int   in_gamut;
    int   in_oetf;
    int   in_curve;
    int   logoutput;
    int   display_gamut;
    int   eotf;
    float rc;
    float gc;
    float bc;
    float ored;
    float og;
    float ob;
    float r_restore;
    float g_restore;
    float b_restore;
    float tp;
    float sp;
    float slope;
    float wmg;
    float insetmat[9];
    float outsetmat[9];
    float in_to_out[9];
    float ts_ss;
    float ts_ts;
    float ts_py;
    float inv_sp;
    float inv_tp;
    float enc_inv_p;
    float ds;
    float lin_floor;
} AgxParams;

typedef char AgxParams_size_check[(sizeof(AgxParams) == 216) ? 1 : -1];

// ---- odt_ and tess_ helpers (copied from the Tesseract twin) ------------------
LDT_FUNC float odt_spowf(float a, float b) {
    return (a <= 0.0f) ? a : _powf(a, b);
}
LDT_FUNC float3 odt_spowf3(float3 a, float b) {
    return make_float3(odt_spowf(a.x, b), odt_spowf(a.y, b), odt_spowf(a.z, b));
}
LDT_FUNC float odt_oetf_davinci_intermediate(float x) {
    return x <= 0.02740668f ? x/10.44426855f : _exp2f(x/0.07329248f - 7.0f) - 0.0075f;
}
LDT_FUNC float odt_oetf_filmlight_tlog(float x) {
    return x < 0.075f ? (x-0.075f)/16.184376489665897f : _expf((x - 0.5520126568606655f)/0.09232902596577353f) - 0.0057048244042473785f;
}
LDT_FUNC float odt_oetf_acescct(float x) {
    return x <= 0.155251141552511f ? (x - 0.0729055341958355f)/10.5402377416545f : _exp2f(x*17.52f - 9.72f);
}
LDT_FUNC float odt_oetf_arri_logc4(float x) {
    return x < -0.7774983977293537f ? x*0.3033266726886969f - 0.7774983977293537f : (_exp2f(14.0f*(x - 0.09286412512218964f)/0.9071358748778103f + 6.0f) - 64.0f)/2231.8263090676883f;
}
LDT_FUNC float odt_oetf_red_log3g10(float x) {
    return x < 0.0f ? (x/15.1927f) - 0.01f : (_powf(10.0f, x/0.224282f) - 1.0f)/155.975327f - 0.01f;
}
LDT_FUNC float odt_oetf_fujifilm_flog2(float x) {
    return x < 0.100686685370811f ? (x - 0.092864f)/8.799461f : (_powf(10.0f, ((x - 0.384316f)/0.245281f))/5.555556f - 0.064829f/5.555556f);
}
LDT_FUNC float3 odt_eotf_pq(float3 rgb, int inverse) {
    const float m1 = 2610.0f/16384.0f;
    const float m2 = 2523.0f/32.0f;
    const float c1 = 107.0f/128.0f;
    const float c2 = 2413.0f/128.0f;
    const float c3 = 2392.0f/128.0f;

    if (inverse == 1) {
        rgb = odt_spowf3(rgb, m1);
        rgb = odt_spowf3(make_float3((c1 + c2*rgb.x)/(1.0f + c3*rgb.x),
                                     (c1 + c2*rgb.y)/(1.0f + c3*rgb.y),
                                     (c1 + c2*rgb.z)/(1.0f + c3*rgb.z)), m2);
    } else {
        rgb = odt_spowf3(rgb, 1.0f/m2);
        rgb = odt_spowf3(make_float3((rgb.x - c1)/(c2 - c3*rgb.x),
                                     (rgb.y - c1)/(c2 - c3*rgb.y),
                                     (rgb.z - c1)/(c2 - c3*rgb.z)), 1.0f/m1);
    }
    return rgb;
}

// ---- tess_ helpers (core/TesseractAlgorithm.h) -----------------------------------
LDT_FUNC float3 tess_vdot9(__constant float* m, float3 v) {
    return make_float3(m[0]*v.x + m[1]*v.y + m[2]*v.z,
                       m[3]*v.x + m[4]*v.y + m[5]*v.z,
                       m[6]*v.x + m[7]*v.y + m[8]*v.z);
}
LDT_FUNC float tess_oetf_arri_logc3(float x) {
    return x < 5.367655f*0.010591f + 0.092809f ? (x - 0.092809f)/5.367655f : (TESS_EXP10F((x - 0.385537f)/0.247190f) - 0.052272f)/5.555556f;
}
LDT_FUNC float tess_oetf_panasonic_vlog(float x) {
    return x < 0.181f ? (x - 0.125f)/5.6f : TESS_EXP10F((x - 0.598206f)/0.241514f) - 0.00873f;
}
LDT_FUNC float tess_oetf_sony_slog3(float x) {
    return x < 171.2102946929f/1023.0f ? (x*1023.0f - 95.0f)*0.01125f/(171.2102946929f - 95.0f) : (TESS_EXP10F(((x*1023.0f - 420.0f)/261.5f))*(0.18f + 0.01f) - 0.01f);
}
LDT_FUNC float tess_oetf_fujifilm_flog(float x) {
    return x < 0.1005377752f ? (x - 0.092864f)/8.735631f : (TESS_EXP10F(((x - 0.790453f)/0.344676f))/0.555556f - 0.009468f/0.555556f);
}
LDT_FUNC float tess_apply_oetf(float x, int tf) {
    switch (tf) {
        case 1:  return odt_oetf_davinci_intermediate(x);
        case 2:  return odt_oetf_filmlight_tlog(x);
        case 3:  return odt_oetf_acescct(x);
        case 4:  return tess_oetf_arri_logc3(x);
        case 5:  return odt_oetf_arri_logc4(x);
        case 6:  return odt_oetf_red_log3g10(x);
        case 7:  return tess_oetf_panasonic_vlog(x);
        case 8:  return tess_oetf_sony_slog3(x);
        case 9:  return odt_oetf_fujifilm_flog2(x);
        case 10: return tess_oetf_fujifilm_flog(x);
        default: return x;
    }
}
LDT_FUNC float3 tess_linearize(float3 rgb, int tf) {
    if (tf == 0) return rgb;
    rgb.x = tess_apply_oetf(rgb.x, tf);
    rgb.y = tess_apply_oetf(rgb.y, tf);
    rgb.z = tess_apply_oetf(rgb.z, tf);
    return rgb;
}
LDT_FUNC float3 tess_eotf_hlg(float3 rgb, int inverse) {
    const float HLG_Lw = 1000.0f;
    const float HLG_Ls = 5.0f;
    const float h_a = 0.17883277f;
    const float h_b = 1.0f - 4.0f*0.17883277f;
    const float h_c = 0.5f - h_a*_logf(4.0f*h_a);
    const float h_g = 1.2f*odt_spowf(1.111f, _log2f(HLG_Lw/1000.0f))*odt_spowf(0.98f, _log2f(_fmaxf(1e-6f, HLG_Ls)/5.0f));
    if (inverse == 1) {
        float Yd = 0.2627f*rgb.x + 0.6780f*rgb.y + 0.0593f*rgb.z;
        rgb = rgb*odt_spowf(Yd, (1.0f - h_g)/h_g);
        // DEVIATION (core/TesseractAlgorithm.h): fmax(0, x) keeps sqrt finite for x < 0.
        rgb.x = rgb.x <= 1.0f/12.0f ? _sqrtf(3.0f*_fmaxf(0.0f, rgb.x)) : h_a*_logf(12.0f*rgb.x - h_b) + h_c;
        rgb.y = rgb.y <= 1.0f/12.0f ? _sqrtf(3.0f*_fmaxf(0.0f, rgb.y)) : h_a*_logf(12.0f*rgb.y - h_b) + h_c;
        rgb.z = rgb.z <= 1.0f/12.0f ? _sqrtf(3.0f*_fmaxf(0.0f, rgb.z)) : h_a*_logf(12.0f*rgb.z - h_b) + h_c;
    } else {
        rgb.x = rgb.x <= 0.5f ? rgb.x*rgb.x/3.0f : (_expf((rgb.x - h_c)/h_a) + h_b)/12.0f;
        rgb.y = rgb.y <= 0.5f ? rgb.y*rgb.y/3.0f : (_expf((rgb.y - h_c)/h_a) + h_b)/12.0f;
        rgb.z = rgb.z <= 0.5f ? rgb.z*rgb.z/3.0f : (_expf((rgb.z - h_c)/h_a) + h_b)/12.0f;
        float Ys = 0.2627f*rgb.x + 0.6780f*rgb.y + 0.0593f*rgb.z;
        rgb = rgb*odt_spowf(Ys, h_g - 1.0f);
    }
    return rgb;
}

// ---- agx_ helpers (core/AgxAlgorithm.h) -----------------------------------------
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

LDT_FUNC float3 agx_processPixel(float3 rgb_in, __constant AgxParams* p) {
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

// ---- Kernel ------------------------------------------------------------------------
__kernel void AgxKernel(__constant AgxParams* p_Params,
                        __global const float4* p_Input,
                        __global float4* p_Output,
                        __constant int4* p_Dims)
{
    const int srcPitch = p_Dims->x;
    const int dstPitch = p_Dims->y;
    const int pw = p_Dims->z;
    const int ph = p_Dims->w;
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= pw || y >= ph) return;

    const float4 src = p_Input[y * srcPitch + x];
    const float3 result = agx_processPixel(src.xyz, p_Params);
    p_Output[y * dstPitch + x] = (float4)(result, src.w);
}
