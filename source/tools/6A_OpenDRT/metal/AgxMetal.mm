// AgxMetal.mm - Metal backend for the AgX view transform (6A Model 5).
//
// The MSL kernel below is a hand kept twin of the AgX device path
// (core/AgxAlgorithm.h plus the odt_ and tess_ helpers it reuses from
// core/OpenDRTAlgorithm.h and core/TesseractAlgorithm.h). It is compiled once
// per MTLCommandQueue at runtime (no .metallib ships) and the pipeline state
// is cached. AgxParams is duplicated in MSL with a byte identical layout
// (216 bytes, ints and floats only); keep the two in step with
// core/AgxParams.h.
//
// The caller has ALREADY run agx_precompute() on the params block; the kernel
// only reads the resolved matrices and scalars. No gamut geometry and no
// atan2 on the device.
//
// GOTCHA: after ANY signature or struct change, extract this string and run
// `xcrun -sdk macosx metal -c` on it; a green host build proves nothing, a
// runtime MSL compile failure only shows as a passthrough. No C++ lambdas in
// MSL. Buffers arrive as float* handles -> reinterpret_cast, never
// newBufferWithBytesNoCopy, never released here.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <unordered_map>
#include <mutex>

#include "../core/AgxAlgorithm.h"

static_assert(sizeof(AgxParams) == 216, "AgxParams changed; update kAgxMetalSrc");

// Pipeline cache (keyed by MTLCommandQueue pointer). File scope statics so the
// symbols never collide with the other 6A Metal files in the monolith.
static std::mutex s_AgxPipelineMutex;
static std::unordered_map<void*, id<MTLComputePipelineState>> s_AgxPipelineCache;

// Metal shader source (MSL twin of the AgxAlgorithm.h device path).
static const char* kAgxMetalSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;

#define LDT_FUNC inline

// Math builtin aliases so the bodies below read the same as the C++/CUDA
// source in core/AgxAlgorithm.h and core/TesseractAlgorithm.h.
#define _powf(x,y)       pow((float)(x),(float)(y))
#define _exp2f(x)        exp2((float)(x))
#define _expf(x)         exp((float)(x))
#define _logf(x)         log((float)(x))
#define _log2f(x)        log2((float)(x))
#define _fmaxf(x,y)      fmax((float)(x),(float)(y))
#define _fminf(x,y)      fmin((float)(x),(float)(y))
#define _sqrtf(x)        sqrt((float)(x))
#define make_float3(a,b,c) float3(a,b,c)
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

static_assert(sizeof(AgxParams) == 216, "AgxParams layout");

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
LDT_FUNC float3 tess_vdot9(constant float* m, float3 v) {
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

LDT_FUNC float3 agx_processPixel(float3 rgb_in, constant AgxParams* p) {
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
kernel void AgxKernel(constant AgxParams* p_Params [[buffer(0)]],
                      device const float4* p_Input  [[buffer(1)]],
                      device float4*       p_Output [[buffer(2)]],
                      constant int4*       p_Dims   [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]])
{
    int srcPitch = p_Dims->x;   // float4 stride (rowBytes/16)
    int dstPitch = p_Dims->y;
    int pw       = p_Dims->z;
    int ph       = p_Dims->w;
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= pw || y >= ph) return;

    float4 src    = p_Input[y * srcPitch + x];
    float3 result = agx_processPixel(src.xyz, p_Params);
    p_Output[y * dstPitch + x] = float4(result, src.w);
}
)METAL";

// Host entry point.
void RunAgxMetalKernel(void* p_CmdQ, int p_Width, int p_Height,
                       int p_SrcRowBytes, int p_DstRowBytes,
                       const AgxParams* p_Params,
                       const float* p_Input, float* p_Output)
{
    if (p_CmdQ == nullptr || p_Params == nullptr || p_Input == nullptr || p_Output == nullptr) return;
    if (p_Width <= 0 || p_Height <= 0) return;

    id<MTLCommandQueue> queue  = (__bridge id<MTLCommandQueue>)p_CmdQ;
    id<MTLDevice>       device = queue.device;

    // Pipeline cache lookup.
    id<MTLComputePipelineState> pipelineState;
    {
        std::unique_lock<std::mutex> lock(s_AgxPipelineMutex);
        auto it = s_AgxPipelineCache.find(p_CmdQ);
        if (it == s_AgxPipelineCache.end()) {
            NSError* err = nil;
            MTLCompileOptions* opts = [MTLCompileOptions new];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            // Runtime guard: setMathMode: does not exist on macOS 13/14.
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
            }
#else
            opts.fastMathEnabled = YES;
#endif
            id<MTLLibrary> lib = [device newLibraryWithSource:@(kAgxMetalSrc)
                                                      options:opts
                                                        error:&err];
            [opts release];
            if (!lib) {
                fprintf(stderr, "[AgX] Metal compile error: %s\n",
                        err.localizedDescription.UTF8String);
                return;
            }
            id<MTLFunction> fn = [lib newFunctionWithName:@"AgxKernel"];
            [lib release];
            if (!fn) {
                fprintf(stderr, "[AgX] Metal function not found\n");
                return;
            }
            pipelineState = [device newComputePipelineStateWithFunction:fn error:&err];
            [fn release];
            if (!pipelineState) {
                fprintf(stderr, "[AgX] Metal pipeline error: %s\n",
                        err.localizedDescription.UTF8String);
                return;
            }
            s_AgxPipelineCache[p_CmdQ] = pipelineState;
        } else {
            pipelineState = it->second;
        }
    }

    // The host passes p_Input / p_Output as id<MTLBuffer> handles: reinterpret,
    // never copy or release them.
    id<MTLBuffer> inBuf  = reinterpret_cast<id<MTLBuffer>>(const_cast<float*>(p_Input));
    id<MTLBuffer> outBuf = reinterpret_cast<id<MTLBuffer>>(p_Output);

    id<MTLBuffer> paramBuf = [device newBufferWithBytes:p_Params
                                                 length:sizeof(AgxParams)
                                                options:MTLResourceStorageModeShared];

    // {srcPitch, dstPitch, width, height}, pitches in float4 units (rowBytes/16).
    int dims[4] = { p_SrcRowBytes / 16, p_DstRowBytes / 16, p_Width, p_Height };
    id<MTLBuffer> dimsBuf = [device newBufferWithBytes:dims
                                                length:sizeof(dims)
                                               options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer>         cmdBuf  = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];

    [encoder setComputePipelineState:pipelineState];
    [encoder setBuffer:paramBuf offset:0 atIndex:0];
    [encoder setBuffer:inBuf    offset:0 atIndex:1];
    [encoder setBuffer:outBuf   offset:0 atIndex:2];
    [encoder setBuffer:dimsBuf  offset:0 atIndex:3];

    MTLSize tg   = MTLSizeMake(16, 16, 1);
    MTLSize grid = MTLSizeMake((NSUInteger)p_Width, (NSUInteger)p_Height, 1);
    [encoder dispatchThreads:grid threadsPerThreadgroup:tg];
    [encoder endEncoding];

    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];

    if (cmdBuf.error) {
        fprintf(stderr, "[AgX] Metal execution error: %s\n",
                cmdBuf.error.localizedDescription.UTF8String);
    }

    [paramBuf release];
    [dimsBuf release];
    // inBuf and outBuf are owned by the host; do NOT release them.
}
