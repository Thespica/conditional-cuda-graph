/**
 * 阶段3：CUDA Graph 版本
 *
 * 问题：带边界检查的迭代收敛
 * - 使用 CUDA Graph 减少 kernel launch 开销
 * - 由于有 IF 分支，需要两个 Graph（有/无 clamp）
 * - 循环和条件判断仍在 Host 端
 *
 * 学习目标：
 * - cudaStreamBeginCapture / cudaStreamEndCapture
 * - cudaGraphInstantiate / cudaGraphLaunch
 * - 理解 Graph 的优势（减少 launch overhead）
 * - 理解 Graph 的局限性：条件分支仍需回到 Host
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
// CUDA Kernels (与阶段2相同)
// ============================================================================

/**
 * Kernel: 检查是否有元素超过上限
 */
__global__ void check_bounds_kernel(const float *V, int n, float max_val,
                                    int *has_overflow) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < n) {
    if (fabsf(V[idx]) > max_val) {
      atomicOr(has_overflow, 1);
    }
  }
}

/**
 * Kernel: 裁剪超限元素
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
 * Kernel: 将每个元素除以 2
 */
__global__ void halve_kernel(float *V, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < n) {
    V[idx] /= 2.0f;
  }
}

/**
 * Kernel: 计算绝对值之和 (Parallel Reduction)
 */
__global__ void reduce_sum_kernel(const float *V, int n, float *sum) {
  __shared__ float sdata[BLOCK_SIZE];

  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  sdata[tid] = (idx < n) ? fabsf(V[idx]) : 0.0f;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    atomicAdd(sum, sdata[0]);
  }
}

/**
 * Kernel: 重置值为 0
 */
__global__ void reset_kernel(float *val) { *val = 0.0f; }

__global__ void reset_int_kernel(int *val) { *val = 0; }

// ============================================================================
// Graph 创建辅助函数
// ============================================================================

/**
 * 创建包含 clamp 的迭代 Graph
 * 操作序列: reset_overflow -> check_bounds -> clamp -> halve -> reset_sum ->
 * reduce
 */
cudaGraphExec_t createGraphWithClamp(cudaStream_t stream, float *d_V, int n,
                                     float max_val, int *d_has_overflow,
                                     float *d_sum, int numBlocks) {
  cudaGraph_t graph;
  cudaGraphExec_t graphExec;

  // 开始捕获
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));

  // 捕获操作序列
  reset_int_kernel<<<1, 1, 0, stream>>>(d_has_overflow);
  check_bounds_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n, max_val,
                                                            d_has_overflow);
  clamp_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n, max_val);
  halve_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n);
  reset_kernel<<<1, 1, 0, stream>>>(d_sum);
  reduce_sum_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n, d_sum);

  // 结束捕获
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

  // 实例化 Graph
  CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

  // 可以销毁原始 graph，graphExec 包含了执行所需的一切
  CUDA_CHECK(cudaGraphDestroy(graph));

  return graphExec;
}

/**
 * 创建不含 clamp 的迭代 Graph
 * 操作序列: reset_overflow -> check_bounds -> halve -> reset_sum -> reduce
 */
cudaGraphExec_t createGraphWithoutClamp(cudaStream_t stream, float *d_V, int n,
                                        float max_val, int *d_has_overflow,
                                        float *d_sum, int numBlocks) {
  cudaGraph_t graph;
  cudaGraphExec_t graphExec;

  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));

  // 不包含 clamp_kernel
  reset_int_kernel<<<1, 1, 0, stream>>>(d_has_overflow);
  check_bounds_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n, max_val,
                                                            d_has_overflow);
  halve_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n);
  reset_kernel<<<1, 1, 0, stream>>>(d_sum);
  reduce_sum_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n, d_sum);

  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));

  return graphExec;
}

/**
 * 创建仅用于检查边界的 Graph
 * 用于在迭代开始时决定使用哪个 Graph
 */
cudaGraphExec_t createCheckBoundsGraph(cudaStream_t stream, float *d_V, int n,
                                       float max_val, int *d_has_overflow,
                                       int numBlocks) {
  cudaGraph_t graph;
  cudaGraphExec_t graphExec;

  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));

  reset_int_kernel<<<1, 1, 0, stream>>>(d_has_overflow);
  check_bounds_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n, max_val,
                                                            d_has_overflow);

  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));

  return graphExec;
}

/**
 * 创建执行 clamp + halve + reduce 的 Graph（用于有 overflow 的情况）
 */
cudaGraphExec_t createClampHalveReduceGraph(cudaStream_t stream, float *d_V,
                                            int n, float max_val, float *d_sum,
                                            int numBlocks) {
  cudaGraph_t graph;
  cudaGraphExec_t graphExec;

  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));

  clamp_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n, max_val);
  halve_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n);
  reset_kernel<<<1, 1, 0, stream>>>(d_sum);
  reduce_sum_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n, d_sum);

  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));

  return graphExec;
}

/**
 * 创建执行 halve + reduce 的 Graph（用于无 overflow 的情况）
 */
cudaGraphExec_t createHalveReduceGraph(cudaStream_t stream, float *d_V, int n,
                                       float max_val, float *d_sum,
                                       int numBlocks) {
  cudaGraph_t graph;
  cudaGraphExec_t graphExec;

  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));

  halve_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n);
  reset_kernel<<<1, 1, 0, stream>>>(d_sum);
  reduce_sum_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, n, d_sum);

  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));

  return graphExec;
}

// ============================================================================
// 主程序
// ============================================================================

int main() {
  std::cout << "========================================\n";
  std::cout << "  Stage 3: CUDA Graph Version\n";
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

  int numBlocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
  std::cout << "  Grid size:           " << numBlocks << " blocks\n\n";

  // ========================================================================
  // 1. 初始化 Host 向量
  // ========================================================================
  std::cout << "Initializing host vector...\n";
  std::vector<float> h_V;
  {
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
  // 4. 创建 CUDA Stream 和 Graphs
  // ========================================================================
  std::cout << "Creating CUDA Graphs...\n";

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  cudaGraphExec_t graphCheckBounds;
  cudaGraphExec_t graphClampHalveReduce;
  cudaGraphExec_t graphHalveReduce;

  {
    NVTX_RANGE_COLOR("Graph Creation", NvtxColor::Orange);
    ScopedTimer timer("Graph Creation");

    // Graph 1: 仅检查边界
    graphCheckBounds = createCheckBoundsGraph(stream, d_V, N, MAX_VAL,
                                              d_has_overflow, numBlocks);

    // Graph 2: Clamp + Halve + Reduce（有 overflow）
    graphClampHalveReduce =
        createClampHalveReduceGraph(stream, d_V, N, MAX_VAL, d_sum, numBlocks);

    // Graph 3: Halve + Reduce（无 overflow）
    graphHalveReduce =
        createHalveReduceGraph(stream, d_V, N, MAX_VAL, d_sum, numBlocks);
  }
  std::cout
      << "  Created 3 graphs: CheckBounds, ClampHalveReduce, HalveReduce\n\n";

  // ========================================================================
  // 5. 迭代循环直到收敛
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
  reset_kernel<<<1, 1, 0, stream>>>(d_sum);
  reduce_sum_kernel<<<numBlocks, BLOCK_SIZE, 0, stream>>>(d_V, N, d_sum);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));

  // WHILE 循环：迭代直到收敛（Host 端控制）
  nvtxRangePushColor("Iteration Loop", NvtxColor::Green);
  while (h_sum >= EPSILON) {
    iteration++;

    // Step 1: 使用 Graph 检查边界
    {
      NVTX_RANGE_COLOR("Check Bounds Graph", NvtxColor::Yellow);
      CUDA_CHECK(cudaGraphLaunch(graphCheckBounds, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaMemcpy(&h_has_overflow, d_has_overflow, sizeof(int),
                            cudaMemcpyDeviceToHost));
    }

    // IF 分支：Host 端决定使用哪个 Graph
    if (h_has_overflow) {
      // 使用包含 clamp 的 Graph
      NVTX_RANGE_COLOR("Graph A (Clamp+Halve+Reduce)", NvtxColor::Red);
      CUDA_CHECK(cudaGraphLaunch(graphClampHalveReduce, stream));
      clamp_count++;

      if (iteration <= 5 || iteration % 10 == 0) {
        std::cout << "  Iteration " << std::setw(3) << iteration
                  << ": Clamped! (Graph A) ";
      }
    } else {
      // 使用不含 clamp 的 Graph
      NVTX_RANGE_COLOR("Graph B (Halve+Reduce)", NvtxColor::Purple);
      CUDA_CHECK(cudaGraphLaunch(graphHalveReduce, stream));

      if (iteration <= 5 || iteration % 10 == 0) {
        std::cout << "  Iteration " << std::setw(3) << iteration
                  << ": No clamp (Graph B) ";
      }
    }

    // 同步并获取 sum
    {
      NVTX_RANGE_COLOR("Sync & Read Sum", NvtxColor::Cyan);
      CUDA_CHECK(cudaStreamSynchronize(stream));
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
  // 6. 复制结果回 Host（用于验证）
  // ========================================================================
  CUDA_CHECK(
      cudaMemcpy(h_V.data(), d_V, N * sizeof(float), cudaMemcpyDeviceToHost));

  // ========================================================================
  // 7. 输出结果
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

  print_vector_stats(h_V, "Final");

  // ========================================================================
  // 8. 清理资源
  // ========================================================================
  CUDA_CHECK(cudaGraphExecDestroy(graphCheckBounds));
  CUDA_CHECK(cudaGraphExecDestroy(graphClampHalveReduce));
  CUDA_CHECK(cudaGraphExecDestroy(graphHalveReduce));
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_V));
  CUDA_CHECK(cudaFree(d_sum));
  CUDA_CHECK(cudaFree(d_has_overflow));

  std::cout << "\n========================================\n";
  std::cout << "  Stage 3 Complete!\n";
  std::cout << "========================================\n";

  return 0;
}
