// cuBLAS SGEMM reference for the cuda-oxide matmul experiment (not part of rustgpt).
// Same protocol as oxide-matmul and current-bench: square N x N row-major C = A * B,
// fp32 inputs, CUBLAS_DEFAULT_MATH (no TF32), one warm-up (+1), 20 runs of
// launch -> cudaDeviceSynchronize on the host clock (fewer, at least 3, when 20 would take
// over 60 s), pageable copies of A + B and of C; medians in ms.
//
//   nvcc -O3 -arch=sm_89 -o sgemm_bench sgemm_bench.cu -lcublas && ./sgemm_bench [N ...]
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "%s: status %d\n", #x, (int)s); exit(1); } } while (0)

static const int REPS = 20;

static std::vector<float> random_vec(size_t len, uint64_t &seed) {
    std::vector<float> v(len);
    for (auto &x : v) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        x = (float)(seed >> 40) / (float)(1ULL << 23) - 1.0f;
    }
    return v;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t h = v.size() / 2;
    return v.size() % 2 ? v[h] : (v[h - 1] + v[h]) / 2;
}

static double ms_since(std::chrono::steady_clock::time_point s) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
}

// Row-major C = A B is column-major C^T = B^T A^T: pass B first.
static void sgemm(cublasHandle_t h, int n, const float *a, const float *b, float *c) {
    const float one = 1.0f, zero = 0.0f;
    CB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, b, n, a, n, &zero, c, n));
}

int main(int argc, char **argv) {
    std::vector<int> sizes;
    for (int i = 1; i < argc; i++) sizes.push_back(atoi(argv[i]));
    if (sizes.empty()) sizes = {256, 512, 1024, 2048, 4096, 8192};
    cublasHandle_t h;
    CB(cublasCreate(&h));
    CB(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
    int ver;
    CB(cublasGetVersion(h, &ver));
    {   // correctness: N = 512 against a CPU double product
        int n = 512; uint64_t seed = 99;
        auto a = random_vec((size_t)n * n, seed), b = random_vec((size_t)n * n, seed);
        float *da, *db, *dc;
        CK(cudaMalloc(&da, 4ull * n * n)); CK(cudaMalloc(&db, 4ull * n * n)); CK(cudaMalloc(&dc, 4ull * n * n));
        CK(cudaMemcpy(da, a.data(), 4ull * n * n, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(db, b.data(), 4ull * n * n, cudaMemcpyHostToDevice));
        sgemm(h, n, da, db, dc);
        std::vector<float> c((size_t)n * n);
        CK(cudaMemcpy(c.data(), dc, 4ull * n * n, cudaMemcpyDeviceToHost));
        double d2 = 0, w2 = 0;
        for (int r = 0; r < n; r++) for (int j = 0; j < n; j++) {
            double w = 0;
            for (int i = 0; i < n; i++) w += (double)a[(size_t)r * n + i] * b[(size_t)i * n + j];
            d2 += (c[(size_t)r * n + j] - w) * (c[(size_t)r * n + j] - w); w2 += w * w;
        }
        fprintf(stderr, "cuBLAS %d; check: N=512 frobenius relative error vs CPU f64 = %.3e\n", ver, std::sqrt(d2 / w2));
        cudaFree(da); cudaFree(db); cudaFree(dc);
    }
    printf("impl\tN\treps\tkernel_ms\th2d_ms\td2h_ms\tgflops\n");
    for (int n : sizes) {
        uint64_t seed = (uint64_t)n;
        size_t bytes = 4ull * n * n;
        auto a = random_vec((size_t)n * n, seed), b = random_vec((size_t)n * n, seed);
        std::vector<float> c((size_t)n * n);
        float *da, *db, *dc;
        CK(cudaMalloc(&da, bytes)); CK(cudaMalloc(&db, bytes)); CK(cudaMalloc(&dc, bytes));
        auto time = [&](const std::function<void()> &f, int reps) {
            std::vector<double> t;
            for (int i = 0; i < reps; i++) {
                auto s = std::chrono::steady_clock::now();
                f();
                CK(cudaDeviceSynchronize());
                t.push_back(ms_since(s));
            }
            return median(t);
        };
        auto h2d_f = [&] { CK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice)); CK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice)); };
        auto d2h_f = [&] { CK(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost)); };
        h2d_f(); double h2d = time(h2d_f, REPS);
        d2h_f(); double d2h = time(d2h_f, REPS);
        auto k = [&] { sgemm(h, n, da, db, dc); };
        double warm = time(k, 1);
        time(k, 1);
        int reps = warm * REPS <= 60000.0 ? REPS : std::max(3, (int)(60000.0 / warm));
        double ms = time(k, reps);
        printf("cublas-sgemm\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.1f\n", n, reps, ms, h2d, d2h, 2.0 * n * (double)n * n / (ms * 1e-3) / 1e9);
        fflush(stdout);
        cudaFree(da); cudaFree(db); cudaFree(dc);
    }
    cublasDestroy(h);
    return 0;
}
