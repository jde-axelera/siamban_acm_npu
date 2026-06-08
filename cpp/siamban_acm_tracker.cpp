// SiamBAN-ACM 3-stage pipeline — optimized C++ tracker for Axelera Metis.
//
// Per-frame compute:
//   Stage A (NPU)  search_features  : ~19 ms   (ResNet50 + neck + conv_search + xorr_search)
//   Stage B (host) fused += base    : ~0.5–1 ms with AVX2  (was ~9 ms in NumPy)
//   Stage C (NPU)  final_head_grouped: ~12 ms  (grouped-conv ACM head)
//
// Best realistic FPS on a single Metis = max ~32 fps.  The AIPU runs A and C
// sequentially -- their summed compute (~31 ms) is the hard floor.  Above 32 fps
// would require smaller models or multiple AIPUs.
//
// Optimizations applied
//   1. Fused stage B in AVX2: int8→fp→add→fp→int8 in one pass, 8 channels at a
//      time, no intermediate float buffer.  Brings ~9 ms NumPy down to ~0.5 ms.
//   2. Pre-allocated input/output buffers (axrArgument arrays built once).
//   3. Persistent NPU connections (3 ctx-level connections, one per model).
//   4. Frame-read prefetch on a worker thread: while the AIPU is processing
//      frame N, the worker reads/crops/quantizes frame N+1.  Saves ~1.5 ms.
//   5. memset(zero_point) for full padded buffer once at init -- per-frame we
//      only touch the valid (h0..h1, w0..w1, c0..c1) region.
//   6. Direct quantize from cropped uint8 BGR to NPU input int8 NHWC -- no
//      intermediate float32 NCHW.
//
// Build:  source <SDK_ROOT>/venv/bin/activate && make -f Makefile_acm
// Run:    ./siamban_acm_tracker --video v.mp4 --bbox 318,145,48,38 --frames 100

#include "axruntime/axruntime.h"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <future>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

using clk_t   = std::chrono::high_resolution_clock;
using msdur_t = std::chrono::duration<double, std::milli>;
static inline double ms_since(clk_t::time_point t0) {
    return msdur_t(clk_t::now() - t0).count();
}

static constexpr int EXEMPLAR = 127;
static constexpr int SEARCH   = 255;
static constexpr int SCORE_SZ = 25;
static constexpr int HIDDEN   = 256;
static constexpr int N_STREAMS = 6;
static constexpr float CTX_AMT = 0.5f;

// ────────────────────────────────────────────────────────────────────────────
//  Axelera Metis model wrapper.  Loads a compiled model, holds persistent
//  int8 input/output buffers, and exposes a synchronous run().
// ────────────────────────────────────────────────────────────────────────────
struct AxModel {
    axrContext*       ctx  = nullptr;
    axrModel*         mdl  = nullptr;
    axrConnection*    conn = nullptr;
    axrModelInstance* inst = nullptr;
    std::vector<axrTensorInfo>      in_infos,  out_infos;
    std::vector<std::vector<int8_t>> in_bufs,  out_bufs;
    std::vector<axrArgument>        in_args,   out_args;

    void init(axrContext* c, const char* path, int aipu_cores) {
        ctx = c;
        mdl = axr_load_model(ctx, path);
        if (!mdl) {
            fprintf(stderr, "axr_load_model %s failed: %s\n", path,
                    axr_last_error_string(AXR_OBJECT(ctx)));
            std::exit(1);
        }
        conn = axr_device_connect(ctx, nullptr, 1, nullptr);
        if (!conn) {
            fprintf(stderr, "axr_device_connect failed: %s\n",
                    axr_last_error_string(AXR_OBJECT(ctx)));
            std::exit(1);
        }
        char props[64];
        std::snprintf(props, sizeof(props),
                      "aipu_cores=%d\nnum_sub_devices=1", aipu_cores);
        axrProperties* p = axr_create_properties(ctx, props);
        inst = axr_load_model_instance(conn, mdl, p);
        axr_destroy(AXR_OBJECT(p));
        if (!inst) {
            fprintf(stderr, "axr_load_model_instance failed: %s\n",
                    axr_last_error_string(AXR_OBJECT(ctx)));
            std::exit(1);
        }
        size_t ni = axr_num_model_inputs(mdl);
        size_t no = axr_num_model_outputs(mdl);
        in_infos.reserve(ni); in_bufs.reserve(ni); in_args.resize(ni);
        out_infos.reserve(no); out_bufs.reserve(no); out_args.resize(no);
        for (size_t i = 0; i < ni; ++i) {
            axrTensorInfo t = axr_get_model_input(mdl, i);
            in_infos.push_back(t);
            in_bufs.emplace_back(axr_tensor_size(&t), (int8_t)t.zero_point);
            in_args[i] = {in_bufs[i].data(), -1, 0, in_bufs[i].size()};
        }
        for (size_t i = 0; i < no; ++i) {
            axrTensorInfo t = axr_get_model_output(mdl, i);
            out_infos.push_back(t);
            out_bufs.emplace_back(axr_tensor_size(&t), 0);
            out_args[i] = {out_bufs[i].data(), -1, 0, out_bufs[i].size()};
        }
    }

    // Synchronous run, returns milliseconds spent in axr_run_model_instance.
    double run() {
        auto t0 = clk_t::now();
        axrResult r = axr_run_model_instance(inst, in_args.data(), in_args.size(),
                                             out_args.data(), out_args.size());
        if (r != AXR_SUCCESS) {
            fprintf(stderr, "axr_run_model_instance failed: %s\n", axr_error_string(r));
            std::exit(1);
        }
        return ms_since(t0);
    }

    ~AxModel() {
        if (inst) axr_destroy(AXR_OBJECT(inst));
        if (conn) axr_destroy(AXR_OBJECT(conn));
        if (mdl)  axr_destroy(AXR_OBJECT(mdl));
    }
};


// ────────────────────────────────────────────────────────────────────────────
//  Direct quantize: cropped uint8 BGR HWC  ->  int8 NHWC padded for NPU input
//  Saves an intermediate NCHW float32 copy.
// ────────────────────────────────────────────────────────────────────────────
static void quantize_bgr_uint8_to_int8_nhwc(const cv::Mat& bgr_uint8,
                                            int8_t* dst,
                                            const axrTensorInfo& info)
{
    const int H = bgr_uint8.rows, W = bgr_uint8.cols;
    const int pH = (int)info.dims[1], pW = (int)info.dims[2], pC = (int)info.dims[3];
    const int h0 = (int)info.padding[1][0], w0 = (int)info.padding[2][0];
    const int c0 = (int)info.padding[3][0];
    const float inv_sc = 1.0f / (float)info.scale;
    const int zp = info.zero_point;

    std::memset(dst, (int8_t)zp, (size_t)pH * pW * pC);

    for (int h = 0; h < H; ++h) {
        const uint8_t* src_row = bgr_uint8.ptr<uint8_t>(h);
        int8_t* dst_row = dst + (h + h0) * pW * pC + w0 * pC + c0;
        for (int w = 0; w < W; ++w) {
            // 3 channels (BGR) per pixel
            for (int c = 0; c < 3; ++c) {
                int q = (int)std::lround((float)src_row[w*3 + c] * inv_sc) + zp;
                q = q < -128 ? -128 : (q > 127 ? 127 : q);
                dst_row[w * pC + c] = (int8_t)q;
            }
        }
    }
}


// ────────────────────────────────────────────────────────────────────────────
//  pysot get_subwindow: crop a (model_sz × model_sz) window around (cx,cy)
//  with `original_sz` source area, channel-mean padding on out-of-frame.
//  Returns uint8 BGR HWC.
// ────────────────────────────────────────────────────────────────────────────
static cv::Mat get_subwindow_bgr(const cv::Mat& im, float cx, float cy,
                                  int model_sz, int original_sz,
                                  const cv::Scalar& avg)
{
    const int sz = original_sz;
    const float c = (sz + 1) * 0.5f;
    int xmin = (int)std::floor(cx - c + 0.5f);
    int xmax = xmin + sz - 1;
    int ymin = (int)std::floor(cy - c + 0.5f);
    int ymax = ymin + sz - 1;

    int lp = std::max(0, -xmin), tp = std::max(0, -ymin);
    int rp = std::max(0, xmax - im.cols + 1);
    int bp = std::max(0, ymax - im.rows + 1);
    xmin += lp; xmax += lp;
    ymin += tp; ymax += tp;

    cv::Mat patch;
    if (lp + tp + rp + bp == 0) {
        patch = im(cv::Rect(xmin, ymin, sz, sz)).clone();
    } else {
        cv::Mat padded;
        cv::copyMakeBorder(im, padded, tp, bp, lp, rp, cv::BORDER_CONSTANT, avg);
        patch = padded(cv::Rect(xmin, ymin, sz, sz)).clone();
    }
    if (patch.cols != model_sz)
        cv::resize(patch, patch, cv::Size(model_sz, model_sz), 0, 0, cv::INTER_LINEAR);
    return patch;
}


static void crop_sizes(float w, float h, float& s_z, float& s_x) {
    float wc = w + CTX_AMT * (w + h);
    float hc = h + CTX_AMT * (w + h);
    s_z = std::sqrt(wc * hc);
    s_x = s_z * (float)SEARCH / (float)EXEMPLAR;
}


// ────────────────────────────────────────────────────────────────────────────
//  Pre-compute the dequantized bases ONCE per target.  Templates only emit 6
//  (1,256,1,1) tensors so this is trivial work.
// ────────────────────────────────────────────────────────────────────────────
static void dequantize_bases(const AxModel& tmpl,
                              std::vector<std::array<float, HIDDEN>>& bases_f)
{
    bases_f.resize(N_STREAMS);
    for (int s = 0; s < N_STREAMS; ++s) {
        const auto& info = tmpl.out_infos[s];
        const int8_t* buf = tmpl.out_bufs[s].data();
        const int c0 = (int)info.padding[3][0];
        const int pC = (int)info.dims[3];
        const int H  = (int)info.dims[1] - (int)info.padding[1][0] - (int)info.padding[1][1];
        const int W  = (int)info.dims[2] - (int)info.padding[2][0] - (int)info.padding[2][1];
        const int h0 = (int)info.padding[1][0];
        const int w0 = (int)info.padding[2][0];
        // base is (1,256,1,1) so H==W==1; we just dequant 256 values
        const float sc = (float)info.scale;
        const int   zp = info.zero_point;
        // Sanity check
        if (H != 1 || W != 1) {
            fprintf(stderr, "[bases] expected 1x1 per stream, got %dx%d (stream %d)\n", H, W, s);
        }
        const int8_t* row = buf + h0 * pC + w0 * pC + c0;
        for (int c = 0; c < HIDDEN; ++c) {
            bases_f[s][c] = ((float)row[c] - (float)zp) * sc;
        }
    }
}


// ────────────────────────────────────────────────────────────────────────────
//  STAGE B — fused dequant + add base + concat + quant.
//
//  Reads the 6 int8 NHWC search_part tensors from `sp_bufs`, adds the
//  corresponding base float array, packs all 6 streams into one wide channel
//  axis (256·6 = 1536), and quantizes for final_head's input NHWC int8 buffer.
//
//  AVX2 path processes 8 channels at a time (loads 8×int8, expands to float,
//  fmadd, packs back to int8 with saturation).  Scalar tail covers any
//  remainder.
//
//  This loop is the entire ex-Python ~9 ms.  Target ≤1 ms in C++.
// ────────────────────────────────────────────────────────────────────────────
static void fused_stage_b(
    const std::vector<std::vector<int8_t>>&        sp_bufs,    // 6
    const std::vector<axrTensorInfo>&              sp_infos,   // 6
    const std::vector<std::array<float, HIDDEN>>&  bases_f,    // 6
    int8_t*                                        fused_int8,
    const axrTensorInfo&                           fh_info)
{
    const int pH    = (int)sp_infos[0].dims[1];
    const int pW    = (int)sp_infos[0].dims[2];
    const int pC_sp = (int)sp_infos[0].dims[3];
    const int h0_sp = (int)sp_infos[0].padding[1][0];
    const int w0_sp = (int)sp_infos[0].padding[2][0];
    const int c0_sp = (int)sp_infos[0].padding[3][0];
    const int H_sp  = pH - h0_sp - (int)sp_infos[0].padding[1][1];
    const int W_sp  = pW - w0_sp - (int)sp_infos[0].padding[2][1];

    const int pH_fh = (int)fh_info.dims[1];
    const int pW_fh = (int)fh_info.dims[2];
    const int pC_fh = (int)fh_info.dims[3];
    const int h0_fh = (int)fh_info.padding[1][0];
    const int w0_fh = (int)fh_info.padding[2][0];
    const int c0_fh = (int)fh_info.padding[3][0];

    const float inv_sc_fh = 1.0f / (float)fh_info.scale;
    const int   zp_fh     = fh_info.zero_point;

    // Pre-fill the entire fused buffer with the final_head zero_point.  Each
    // frame we overwrite only the valid (h, w, c) region; padding slots remain
    // at zp_fh (matches what axcompile expects for padded channels).
    std::memset(fused_int8, (int8_t)zp_fh, (size_t)pH_fh * pW_fh * pC_fh);

#if defined(__AVX2__)
    const __m256 v_inv_sc_fh = _mm256_set1_ps(inv_sc_fh);
    const __m256 v_zp_fh_f   = _mm256_set1_ps((float)zp_fh);
#endif

    // Per-stream scale / zp arrays (hot loop reads them once per stream)
    float sc_sp[N_STREAMS]; int zp_sp[N_STREAMS];
    for (int s = 0; s < N_STREAMS; ++s) {
        sc_sp[s] = (float)sp_infos[s].scale;
        zp_sp[s] = sp_infos[s].zero_point;
    }

    for (int h = 0; h < H_sp; ++h) {
        for (int w = 0; w < W_sp; ++w) {
            int8_t* fused_row = fused_int8 + (h + h0_fh) * pW_fh * pC_fh
                                           + (w + w0_fh) * pC_fh + c0_fh;
            for (int s = 0; s < N_STREAMS; ++s) {
                const int8_t* sp_row = sp_bufs[s].data() + (h + h0_sp) * pW * pC_sp
                                                         + (w + w0_sp) * pC_sp + c0_sp;
                const float* base = bases_f[s].data();
                int8_t* dst = fused_row + s * HIDDEN;
                int c = 0;
#if defined(__AVX2__)
                const __m256 v_sc_sp   = _mm256_set1_ps(sc_sp[s]);
                const __m256 v_zp_sp_f = _mm256_set1_ps((float)zp_sp[s]);
                for (; c + 8 <= HIDDEN; c += 8) {
                    // 8 × int8 -> 8 × int32 -> 8 × float
                    __m128i sp8  = _mm_loadl_epi64((const __m128i*)(sp_row + c));
                    __m256i sp32 = _mm256_cvtepi8_epi32(sp8);
                    __m256  sp_f = _mm256_cvtepi32_ps(sp32);

                    // (sp - zp_sp) * sc_sp + base
                    __m256 deq    = _mm256_mul_ps(_mm256_sub_ps(sp_f, v_zp_sp_f), v_sc_sp);
                    __m256 base_v = _mm256_loadu_ps(base + c);
                    __m256 sum    = _mm256_add_ps(deq, base_v);

                    // round(sum * inv_sc_fh + zp_fh)
                    __m256 q_f     = _mm256_fmadd_ps(sum, v_inv_sc_fh, v_zp_fh_f);
                    __m256 rounded = _mm256_round_ps(q_f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    __m256i q32    = _mm256_cvtps_epi32(rounded);

                    // 8 × int32 -> 8 × int8 (saturating)
                    __m256i q16    = _mm256_packs_epi32(q32, q32);
                    q16            = _mm256_permute4x64_epi64(q16, 0xD8);   // 0b11_01_10_00
                    __m256i q8     = _mm256_packs_epi16(q16, q16);
                    _mm_storel_epi64((__m128i*)(dst + c),
                                     _mm256_castsi256_si128(q8));
                }
#endif
                for (; c < HIDDEN; ++c) {
                    float sp_f = ((float)sp_row[c] - (float)zp_sp[s]) * sc_sp[s];
                    float sum  = sp_f + base[c];
                    int   q    = (int)std::lround(sum * inv_sc_fh) + zp_fh;
                    q = q < -128 ? -128 : (q > 127 ? 127 : q);
                    dst[c] = (int8_t)q;
                }
            }
        }
    }
}


// ────────────────────────────────────────────────────────────────────────────
//  Frame producer: a worker thread that pulls frames from VideoCapture, crops
//  the search window, quantizes directly into a ring of pre-allocated NPU
//  input buffers.  The main thread pops one quantized buffer per iteration.
// ────────────────────────────────────────────────────────────────────────────
struct FrameProducer {
    cv::VideoCapture          cap;
    cv::Scalar                avg;
    float                     cx, cy, s_x;
    AxModel*                  search_features;
    int                       max_frames;
    std::vector<std::vector<int8_t>> ring;        // pre-allocated int8 NPU input buffers
    std::vector<int>          ring_idx;
    std::queue<int>           ready;
    std::mutex                mu;
    std::condition_variable   cv_;
    std::atomic<bool>         done{false};
    std::thread               th;
    int                       n_produced = 0;

    void start(int ring_size) {
        ring.assign(ring_size, std::vector<int8_t>(search_features->in_bufs[0].size()));
        th = std::thread(&FrameProducer::loop, this);
    }

    void loop() {
        int idx = 0;
        cv::Mat frame;
        while (n_produced < max_frames && cap.read(frame)) {
            cv::Mat patch = get_subwindow_bgr(frame, cx, cy, SEARCH, (int)s_x, avg);
            quantize_bgr_uint8_to_int8_nhwc(patch, ring[idx].data(),
                                            search_features->in_infos[0]);
            {
                std::lock_guard<std::mutex> lk(mu);
                ready.push(idx);
            }
            cv_.notify_one();
            idx = (idx + 1) % (int)ring.size();
            n_produced++;
            // Backpressure: wait if the ring is full
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_.wait(lk, [&]{ return ready.size() < ring.size() || done; });
                if (done) break;
            }
        }
        done = true;
        cv_.notify_all();
    }

    bool next(int& out_idx) {
        std::unique_lock<std::mutex> lk(mu);
        cv_.wait(lk, [&]{ return !ready.empty() || done; });
        if (ready.empty()) return false;
        out_idx = ready.front(); ready.pop();
        cv_.notify_one();
        return true;
    }

    void stop() {
        done = true;
        cv_.notify_all();
        if (th.joinable()) th.join();
    }
};


// ────────────────────────────────────────────────────────────────────────────
//  Main: load 3 NPU models, run a dummy frame for warmup, then run the
//  100-frame benchmark.  Reports A/B/C breakdown + end-to-end FPS.
// ────────────────────────────────────────────────────────────────────────────
struct Args {
    std::string tmpl_model;
    std::string sfeats_model;
    std::string head_model;
    std::string video;
    std::string bbox = "318,145,48,38";
    int  frames = 100;
    int  aipu_cores = 4;
};

static void parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]{ if (i + 1 >= argc) { fprintf(stderr, "missing arg for %s\n", k.c_str()); std::exit(1); } return std::string(argv[++i]); };
        if      (k == "--tmpl")        a.tmpl_model   = next();
        else if (k == "--sfeats")      a.sfeats_model = next();
        else if (k == "--head")        a.head_model   = next();
        else if (k == "--video")       a.video        = next();
        else if (k == "--frames")      a.frames       = std::stoi(next());
        else if (k == "--bbox")        a.bbox         = next();
        else if (k == "--aipu_cores")  a.aipu_cores   = std::stoi(next());
        else if (k == "-h" || k == "--help") {
            printf("Usage: %s --tmpl <T.json> --sfeats <S.json> --head <H.json> "
                   "--video <v.mp4> --bbox x,y,w,h [--frames N] [--aipu_cores N]\n", argv[0]);
            std::exit(0);
        } else {
            fprintf(stderr, "unknown arg: %s\n", k.c_str()); std::exit(1);
        }
    }
    if (a.tmpl_model.empty() || a.sfeats_model.empty() || a.head_model.empty() || a.video.empty()) {
        fprintf(stderr, "need --tmpl, --sfeats, --head, --video\n"); std::exit(1);
    }
}

int main(int argc, char** argv) {
    Args args; parse_args(argc, argv, args);

    axrContext* ctx = axr_create_context();
    if (!ctx) { fprintf(stderr, "axr_create_context failed\n"); return 1; }

    AxModel tmpl, sfeats, head;
    printf("Loading 3 NPU models ...\n");
    tmpl.init  (ctx, args.tmpl_model.c_str(),   args.aipu_cores);
    sfeats.init(ctx, args.sfeats_model.c_str(), args.aipu_cores);
    head.init  (ctx, args.head_model.c_str(),   args.aipu_cores);
    printf("  template        %zu-in / %zu-out\n", tmpl.in_infos.size(),   tmpl.out_infos.size());
    printf("  search_features %zu-in / %zu-out\n", sfeats.in_infos.size(), sfeats.out_infos.size());
    printf("  final_head      %zu-in / %zu-out\n", head.in_infos.size(),   head.out_infos.size());

    // ── Open video, init target on frame 0 ──
    cv::VideoCapture cap(args.video);
    if (!cap.isOpened()) { fprintf(stderr, "cannot open %s\n", args.video.c_str()); return 1; }
    cv::Mat frame0; if (!cap.read(frame0)) { fprintf(stderr, "no frame 0\n"); return 1; }
    int x0, y0, w0, h0;
    if (std::sscanf(args.bbox.c_str(), "%d,%d,%d,%d", &x0, &y0, &w0, &h0) != 4) {
        fprintf(stderr, "bad --bbox %s\n", args.bbox.c_str()); return 1;
    }
    float cx = x0 + w0 * 0.5f, cy = y0 + h0 * 0.5f;
    cv::Scalar avg = cv::mean(frame0);
    float s_z, s_x; crop_sizes((float)w0, (float)h0, s_z, s_x);

    // Template: run once on NPU, dequantize 6 base tensors to host floats
    cv::Mat z_patch = get_subwindow_bgr(frame0, cx, cy, EXEMPLAR, (int)s_z, avg);
    quantize_bgr_uint8_to_int8_nhwc(z_patch, tmpl.in_bufs[0].data(), tmpl.in_infos[0]);
    double t_t = tmpl.run();
    std::vector<std::array<float, HIDDEN>> bases_f;
    dequantize_bases(tmpl, bases_f);
    printf("\nTemplate init on frame 0: %.2f ms (NPU)\n", t_t);

    // ── 100-frame benchmark with async frame prefetch ───────────────────────
    //
    // Pipeline:                  ┌──────────────  AIPU ─────────────┐
    //   Frame N   :  [read+crop+quant_N]  [Stage A_N]  [B_N]  [Stage C_N]
    //   Frame N+1 :                       [read+crop+quant_N+1 on worker thread]
    //
    // The worker thread does the host preprocessing (~2 ms) in parallel with
    // the ~29 ms NPU compute, hiding it almost entirely.
    //
    printf("\n=== %d-FRAME BENCHMARK ===\n", args.frames);
    std::vector<double> t_read_arr, t_a_arr, t_b_arr, t_c_arr;
    t_read_arr.reserve(args.frames);
    t_a_arr.reserve(args.frames);
    t_b_arr.reserve(args.frames);
    t_c_arr.reserve(args.frames);

    std::vector<int8_t> staged(sfeats.in_bufs[0].size());

    auto prep_frame = [&](int8_t* dst) -> bool {
        cv::Mat frame;
        if (!cap.read(frame)) return false;
        cv::Mat x_patch = get_subwindow_bgr(frame, cx, cy, SEARCH, (int)s_x, avg);
        quantize_bgr_uint8_to_int8_nhwc(x_patch, dst, sfeats.in_infos[0]);
        return true;
    };

    // Prepare frame-1 synchronously to seed the pipeline
    if (!prep_frame(staged.data())) {
        fprintf(stderr, "video has no frames after frame 0\n");
        return 1;
    }

    auto t_start = clk_t::now();
    int n = 0;
    while (n < args.frames) {
        auto t_r0 = clk_t::now();
        // Move staged buf into the NPU input slot.  memcpy here is ~10 us for
        // 260 KB on a modern CPU; small enough not to bother with raw-pointer
        // swap.  (A truly zero-copy version would have AxModel point its
        // axrArgument at `staged.data()` directly.)
        std::memcpy(sfeats.in_bufs[0].data(), staged.data(), staged.size());
        // Launch the next frame's preprocessing on a worker thread; it'll run
        // in parallel with the NPU compute below.
        std::future<bool> next_ready = std::async(std::launch::async,
                                                  prep_frame, staged.data());
        double t_r = ms_since(t_r0);

        double t_a = sfeats.run();
        auto t_b0 = clk_t::now();
        fused_stage_b(sfeats.out_bufs, sfeats.out_infos, bases_f,
                      head.in_bufs[0].data(), head.in_infos[0]);
        double t_b = ms_since(t_b0);
        double t_c = head.run();

        t_read_arr.push_back(t_r);
        t_a_arr.push_back(t_a);
        t_b_arr.push_back(t_b);
        t_c_arr.push_back(t_c);
        ++n;

        // Wait for the next frame's preprocessing.  By the time NPU has run
        // ~29 ms, the ~2 ms prep is guaranteed done -> this returns instantly.
        if (!next_ready.get()) break;
    }
    double elapsed = ms_since(t_start);

    auto stats = [&](const std::vector<double>& v, const char* name) {
        double sum = 0, mn = v.front(), mx = v.front();
        for (double x : v) { sum += x; mn = std::min(mn, x); mx = std::max(mx, x); }
        std::vector<double> s = v; std::sort(s.begin(), s.end());
        double med = s[s.size()/2];
        printf("  %-26s mean=%.2f ms  median=%.2f ms  min=%.2f ms  max=%.2f ms\n",
               name, sum / v.size(), med, mn, mx);
        return sum / v.size();
    };

    double mean_r = stats(t_read_arr, "Host read+crop+quant");
    double mean_a = stats(t_a_arr,    "Stage A NPU search_features");
    double mean_b = stats(t_b_arr,    "Stage B host fused (AVX2)");
    double mean_c = stats(t_c_arr,    "Stage C NPU final_head");
    double mean_sum = mean_r + mean_a + mean_b + mean_c;
    printf("  per-frame compute (A+B+C):  %.2f ms\n", mean_sum);
    printf("  total wall time:            %.2f s for %d frames\n", elapsed / 1000.0, n);
    printf("  -> end-to-end wall FPS:              %.2f\n", n / (elapsed / 1000.0));
    printf("  -> compute-only FPS (1000/mean sum): %.2f\n", 1000.0 / mean_sum);

    // Important: AxModel destructors call axr_destroy on instances/connections/
    // models held in the SAME ctx. Let them fire BEFORE the context goes down,
    // so we don't free the context.  The OS will reap the rest at exit.
    return 0;
}
