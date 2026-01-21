/**
 * 阶段2：GPU 基础版本
 *
 * 问题：带边界检查的迭代收敛
 * - 使用 CUDA Kernel 实现并行计算
 * - 循环和条件判断仍在 Host 端
 *
 * 学习目标：
 * - cudaMalloc / cudaMemcpy 内存管理
 * - Kernel 启动配置 <<<blocks, threads>>>
 * - 基础 Reduction 模式
 * - Host-Device 同步
 */

#include <cmath>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <vector>

#include "../common/nvtx_helper.h"
#include "../common/timer.h"
#include "../common/utils.h"

// ============================================================================
// 配置参数
// ============================================================================

constexpr size_t N = 10'000'000;    // 向量大小：1000万元素
constexpr float MAX_VAL = 50.0f;    // 边界上限：超过此值需要裁剪
constexpr float EPSILON = 1.0f;     // 收敛阈值：sum < epsilon 时停止
constexpr float INIT_MIN = -100.0f; // 初始化最小值
constexpr float INIT_MAX = 100.0f;  // 初始化最大值

constexpr int BLOCK_SIZE = 256; // 每个 block 的线程数

// ============================================================================
// CUDA 错误检查宏
// ============================================================================

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at "         \
                << __FILE__ << ":" << __LINE__ << std::endl;                   \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// ============================================================================
// CUDA Kernels
// ============================================================================

/**
 * Kernel 1: 检查是否有元素超过上限
 * 使用原子操作设置标志位
 */
__global__ void check_bounds_kernel(const float *V, int n, float max_val,
                                    int *has_overflow) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < n) {
    if (fabsf(V[idx]) > max_val) {
      // 只要有一个超限，就设置标志
      atomicOr(has_overflow, 1);
    }
  }
}

/**
 * Kernel 2: 裁剪超限元素到 [-max_val, max_val]
 */
__global__ void clamp_kernel(float *V, int n, float max_val) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < n) {
    float val = V[idx];
    if (val > max_val) {
      V[idx] = max_val;
    } else if (val < -max_val) {
      V[idx] = -max_val;
    }
  }
}

/**
 * Kernel 3: 将每个元素除以 2
 */
__global__ void halve_kernel(float *V, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < n) {
    V[idx] /= 2.0f;
  }
}

/**
 * Kernel 4: 计算绝对值之和 (Parallel Reduction)
 *
 * 这是一个经典的并行归约实现：
 * 1. 每个线程加载一个元素到共享内存
 * 2. 在 block 内进行树形归约
 * 3. 每个 block 的结果通过原子操作累加到全局结果
 */
__global__ void reduce_sum_kernel(const float *V, int n, float *sum) {
  __shared__ float sdata[BLOCK_SIZE];

  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // 加载数据到共享内存（取绝对值）
  sdata[tid] = (idx < n) ? fabsf(V[idx]) : 0.0f;
  __syncthreads();

  // Block 内树形归约
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }

  // Block 0 线程将结果原子加到全局 sum
  if (tid == 0) {
    atomicAdd(sum, sdata[0]);
  }
}

/**
 * Kernel: 将值重置为 0（用于每次 reduce 前清零）
 */
__global__ void reset_kernel(float *val) { *val = 0.0f; }

__global__ void reset_int_kernel(int *val) { *val = 0; }

// ============================================================================
// 主程序
// ============================================================================

int main() {
  std::cout << "========================================\n";
  std::cout << "  Stage 2: GPU Basic Version\n";
  std::cout << "========================================\n\n";

  // ========================================================================
  // 0. 获取 GPU 信息
  // ========================================================================
  int device;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  std::cout << "GPU Device: " << prop.name << "\n";
  std::cout << "Compute Capability: " << prop.major << "." << prop.minor
            << "\n\n";

  // 打印配置
  std::cout << "Configuration:\n";
  std::cout << "  Vector size (N):     " << N << "\n";
  std::cout << "  Clamp threshold:     " << MAX_VAL << "\n";
  std::cout << "  Convergence epsilon: " << EPSILON << "\n";
  std::cout << "  Block size:          " << BLOCK_SIZE << "\n";
  std::cout << "\n";

  // 计算 grid 大小
  int numBlocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
  std::cout << "  Grid size:           " << numBlocks << " blocks\n\n";

  // ========================================================================
  // 1. 初始化 Host 向量
  // ========================================================================
  std::cout << "Initializing host vector...\n";
  std::vector<float> h_V;
  {
    NVTX_RANGE_COLOR("Host Init", NvtxColor::Blue);
    ScopedTimer timer("Host Init");
    init_vector(h_V, N, INIT_MIN, INIT_MAX);
  }
  print_vector_stats(h_V, "Initial");
  std::cout << "\n";

  // ========================================================================
  // 2. 分配 Device 内存
  // ========================================================================
  std::cout << "Allocating device memory...\n";

  float *d_V;
  float *d_sum;
  int *d_has_overflow;

  {
    ScopedTimer timer("cudaMalloc");
    CUDA_CHECK(cudaMalloc(&d_V, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_has_overflow, sizeof(int)));
  }

  // ========================================================================
  // 3. 复制数据到 Device
  // ========================================================================
  std::cout << "Copying data to device...\n";
  {
    ScopedTimer timer("cudaMemcpy H2D");
    CUDA_CHECK(
        cudaMemcpy(d_V, h_V.data(), N * sizeof(float), cudaMemcpyHostToDevice));
  }
  std::cout << "\n";

  // ========================================================================
  // 4. 迭代循环直到收敛
  // ========================================================================
  std::cout << "Starting iteration loop...\n";
  std::cout << "----------------------------------------\n";

  Timer total_timer;
  total_timer.start();

  int iteration = 0;
  int clamp_count = 0;
  float h_sum = 0.0f;
  int h_has_overflow = 0;

  // 先计算初始 sum
  {
    NVTX_RANGE_COLOR("Initial Reduce", NvtxColor::Cyan);
    reset_kernel<<<1, 1>>>(d_sum);
    reduce_sum_kernel<<<numBlocks, BLOCK_SIZE>>>(d_V, N, d_sum);
    CUDA_CHECK(
        cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
  }

  // WHILE 循环：迭代直到收敛（Host 端控制）
  nvtxRangePushColor("Iteration Loop", NvtxColor::Green);
  while (h_sum >= EPSILON) {
    iteration++;

    // Step 1: 检查是否有超限元素
    {
      NVTX_RANGE_COLOR("Check Bounds", NvtxColor::Yellow);
      reset_int_kernel<<<1, 1>>>(d_has_overflow);
      check_bounds_kernel<<<numBlocks, BLOCK_SIZE>>>(d_V, N, MAX_VAL,
                                                     d_has_overflow);
      CUDA_CHECK(cudaMemcpy(&h_has_overflow, d_has_overflow, sizeof(int),
                            cudaMemcpyDeviceToHost));
    }

    // IF 分支：Host 端决定是否裁剪（Host 端控制）
    if (h_has_overflow) {
      NVTX_RANGE_COLOR("Clamp", NvtxColor::Red);
      clamp_kernel<<<numBlocks, BLOCK_SIZE>>>(d_V, N, MAX_VAL);
      clamp_count++;

      if (iteration <= 5 || iteration % 10 == 0) {
        std::cout << "  Iteration " << std::setw(3) << iteration
                  << ": Clamped! ";
      }
    } else {
      if (iteration <= 5 || iteration % 10 == 0) {
        std::cout << "  Iteration " << std::setw(3) << iteration
                  << ": No clamp ";
      }
    }

    // Step 2: 缩放操作
    {
      NVTX_RANGE_COLOR("Halve", NvtxColor::Purple);
      halve_kernel<<<numBlocks, BLOCK_SIZE>>>(d_V, N);
    }

    // Step 3: 计算新的 sum
    {
      NVTX_RANGE_COLOR("Reduce Sum", NvtxColor::Cyan);
      reset_kernel<<<1, 1>>>(d_sum);
      reduce_sum_kernel<<<numBlocks, BLOCK_SIZE>>>(d_V, N, d_sum);
      CUDA_CHECK(
          cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    }

    // 打印进度
    if (iteration <= 5 || iteration % 10 == 0) {
      std::cout << "| sum = " << std::scientific << std::setprecision(4)
                << h_sum << "\n";
    }
  }
  nvtxRangePop(); // End Iteration Loop

  total_timer.stop();

  // ========================================================================
  // 5. 复制结果回 Host（用于验证）
  // ========================================================================
  CUDA_CHECK(
      cudaMemcpy(h_V.data(), d_V, N * sizeof(float), cudaMemcpyDeviceToHost));

  // ========================================================================
  // 6. 输出结果
  // ========================================================================
  std::cout << "----------------------------------------\n\n";
  std::cout << "Results:\n";
  std::cout << "  Total iterations:    " << iteration << "\n";
  std::cout << "  Clamp operations:    " << clamp_count << "\n";
  std::cout << "  Final sum:           " << std::scientific << h_sum << "\n";
  std::cout << "  Total time:          " << std::fixed << std::setprecision(2)
            << total_timer.elapsed_ms() << " ms\n";
  std::cout << "  Time per iteration:  " << std::fixed << std::setprecision(4)
            << total_timer.elapsed_ms() / iteration << " ms\n";
  std::cout << "\n";

  // 打印最终状态
  print_vector_stats(h_V, "Final");

  // ========================================================================
  // 7. 清理资源
  // ========================================================================
  CUDA_CHECK(cudaFree(d_V));
  CUDA_CHECK(cudaFree(d_sum));
  CUDA_CHECK(cudaFree(d_has_overflow));

  std::cout << "\n========================================\n";
  std::cout << "  Stage 2 Complete!\n";
  std::cout << "========================================\n";

  return 0;
}
