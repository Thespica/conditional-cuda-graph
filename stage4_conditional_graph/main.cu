/**
 * 阶段4：Conditional Graph 版本
 *
 * 问题：带边界检查的迭代收敛
 * - 使用 CUDA Conditional Node 实现 GPU 端控制流
 * - WHILE 条件节点：迭代直到收敛
 * - IF 条件节点：根据是否有超限元素决定是否执行裁剪
 * - 整个迭代过程只需一次 graph launch！
 *
 * 学习目标：
 * - cudaGraphConditionalHandleCreate
 * - cudaGraphCondTypeWhile / cudaGraphCondTypeIf
 * - cudaGraphSetConditional (device 端调用)
 * - 嵌套条件节点（WHILE 内嵌套 IF）
 *
 * 要求：CUDA 12.4+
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
 * Kernel: 检查边界并设置 IF 条件句柄
 * 如果有任何元素超过上限，设置条件为 1（执行 IF body）
 */
__global__ void
check_bounds_and_set_if_handle(const float *V, int n, float max_val,
                               cudaGraphConditionalHandle handle_if,
                               int *has_overflow_out // 可选：用于调试输出
) {
  // 使用共享内存进行 block 内归约
  __shared__ int block_has_overflow;

  if (threadIdx.x == 0) {
    block_has_overflow = 0;
  }
  __syncthreads();

  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < n && fabsf(V[idx]) > max_val) {
    block_has_overflow = 1; // 原子性不重要，只要能设为1
  }
  __syncthreads();

  // 每个 block 的第一个线程检查结果
  if (threadIdx.x == 0 && block_has_overflow) {
    // 使用原子操作确保任何 block 发现 overflow 都能设置
    atomicOr(has_overflow_out, 1);
  }

  // 全局同步后设置条件（只有一个线程执行）
  // 注意：这里我们让所有发现overflow的block都尝试设置，只要有一个设置成功即可
  if (threadIdx.x == 0 && block_has_overflow) {
    cudaGraphSetConditional(handle_if, 1);
  }
}

/**
 * Kernel: 重置 IF 条件和 overflow 标志（每次迭代开始时调用）
 */
__global__ void reset_if_condition(cudaGraphConditionalHandle handle_if,
                                   int *has_overflow) {
  *has_overflow = 0;
  cudaGraphSetConditional(handle_if, 0); // 默认不执行 clamp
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
 * Kernel: 计算绝对值之和并设置 WHILE 条件
 * 如果 sum >= epsilon，设置条件为 1（继续循环）
 */
__global__ void reduce_sum_kernel(const float *V, int n, float *partial_sums) {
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
    partial_sums[blockIdx.x] = sdata[0];
  }
}

/**
 * Kernel: 最终归约并设置 WHILE 条件
 */
__global__ void
final_reduce_and_set_while_handle(const float *partial_sums, int num_blocks,
                                  float epsilon,
                                  cudaGraphConditionalHandle handle_while,
                                  float *sum_out, int *iteration_count) {
  __shared__ float sdata[BLOCK_SIZE];

  int tid = threadIdx.x;

  // 加载 partial sums（可能需要多轮）
  float sum = 0.0f;
  for (int i = tid; i < num_blocks; i += blockDim.x) {
    sum += partial_sums[i];
  }
  sdata[tid] = sum;
  __syncthreads();

  // Block 内归约
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    float final_sum = sdata[0];
    *sum_out = final_sum;

    // 增加迭代计数
    atomicAdd(iteration_count, 1);

    // 设置 WHILE 条件：如果 sum >= epsilon，继续循环
    if (final_sum >= epsilon) {
      cudaGraphSetConditional(handle_while, 1);
    } else {
      cudaGraphSetConditional(handle_while, 0);
    }
  }
}

/**
 * Kernel: 重置值
 */
__global__ void reset_float_kernel(float *val) { *val = 0.0f; }

__global__ void reset_int_kernel(int *val) { *val = 0; }

// ============================================================================
// 主程序
// ============================================================================

int main() {
  std::cout << "========================================\n";
  std::cout << "  Stage 4: Conditional Graph Version\n";
  std::cout << "========================================\n\n";

  // ========================================================================
  // 0. 获取 GPU 信息并检查支持
  // ========================================================================
  int device;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  std::cout << "GPU Device: " << prop.name << "\n";
  std::cout << "Compute Capability: " << prop.major << "." << prop.minor
            << "\n";

  // 检查是否支持 Conditional Nodes（需要 CC 7.0+）
  if (prop.major < 7) {
    std::cerr << "Error: Conditional nodes require Compute Capability 7.0+\n";
    return 1;
  }
  std::cout << "Conditional Nodes: Supported\n\n";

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
  float *d_partial_sums;
  float *d_sum;
  int *d_has_overflow;
  int *d_iteration_count;

  {
    ScopedTimer timer("cudaMalloc");
    CUDA_CHECK(cudaMalloc(&d_V, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_sums, numBlocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_has_overflow, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_iteration_count, sizeof(int)));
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

  // 初始化计数器
  CUDA_CHECK(cudaMemset(d_iteration_count, 0, sizeof(int)));
  std::cout << "\n";

  // ========================================================================
  // 4. 创建 Conditional Graph
  // ========================================================================
  std::cout << "Creating Conditional Graph...\n";

  cudaGraph_t graph;
  cudaGraphExec_t graphExec;
  cudaStream_t stream;

  CUDA_CHECK(cudaStreamCreate(&stream));
  CUDA_CHECK(cudaGraphCreate(&graph, 0));

  {
    NVTX_RANGE_COLOR("Graph Construction", NvtxColor::Orange);
    ScopedTimer timer("Graph Construction");

    // 创建条件句柄
    cudaGraphConditionalHandle handle_while, handle_if;

    // WHILE 句柄：初始值设为 1（至少执行一次）
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle_while, graph, 1,
                                                cudaGraphCondAssignDefault));

    // IF 句柄：初始值设为 0（默认不执行 clamp）
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle_if, graph, 0,
                                                cudaGraphCondAssignDefault));

    // -------------------------------------------------------------------
    // 创建 WHILE 条件节点
    // -------------------------------------------------------------------
    cudaGraphNode_t whileNode;
    cudaGraphNodeParams whileParams = {};
    whileParams.type = cudaGraphNodeTypeConditional;
    whileParams.conditional.handle = handle_while;
    whileParams.conditional.type = cudaGraphCondTypeWhile;
    whileParams.conditional.size = 1;

    CUDA_CHECK(cudaGraphAddNode(&whileNode, graph, nullptr, 0, &whileParams));

    // 获取 WHILE body graph
    cudaGraph_t whileBodyGraph = whileParams.conditional.phGraph_out[0];

    // -------------------------------------------------------------------
    // 在 WHILE body 中添加节点
    // -------------------------------------------------------------------

    // Node 1: 重置 IF 条件
    cudaGraphNode_t resetIfNode;
    cudaGraphNodeParams resetIfParams = {};
    resetIfParams.type = cudaGraphNodeTypeKernel;
    resetIfParams.kernel.func = (void *)reset_if_condition;
    resetIfParams.kernel.gridDim = dim3(1);
    resetIfParams.kernel.blockDim = dim3(1);
    resetIfParams.kernel.sharedMemBytes = 0;

    void *resetIfArgs[2] = {&handle_if, &d_has_overflow};
    resetIfParams.kernel.kernelParams = resetIfArgs;

    CUDA_CHECK(cudaGraphAddNode(&resetIfNode, whileBodyGraph, nullptr, 0,
                                &resetIfParams));

    // Node 2: 检查边界并设置 IF 条件
    cudaGraphNode_t checkBoundsNode;
    cudaGraphNodeParams checkParams = {};
    checkParams.type = cudaGraphNodeTypeKernel;
    checkParams.kernel.func = (void *)check_bounds_and_set_if_handle;
    checkParams.kernel.gridDim = dim3(numBlocks);
    checkParams.kernel.blockDim = dim3(BLOCK_SIZE);
    checkParams.kernel.sharedMemBytes = 0;

    int n_int = static_cast<int>(N);
    void *checkArgs[4] = {&d_V, &n_int, (void *)&MAX_VAL, &handle_if};
    // 注意：需要传递 has_overflow_out
    void *checkArgsAll[5] = {&d_V, &n_int, (void *)&MAX_VAL, &handle_if,
                             &d_has_overflow};
    checkParams.kernel.kernelParams = checkArgsAll;

    CUDA_CHECK(cudaGraphAddNode(&checkBoundsNode, whileBodyGraph, &resetIfNode,
                                1, &checkParams));

    // -------------------------------------------------------------------
    // Node 3: IF 条件节点（裁剪分支）
    // -------------------------------------------------------------------
    cudaGraphNode_t ifNode;
    cudaGraphNodeParams ifParams = {};
    ifParams.type = cudaGraphNodeTypeConditional;
    ifParams.conditional.handle = handle_if;
    ifParams.conditional.type = cudaGraphCondTypeIf;
    ifParams.conditional.size = 1;

    CUDA_CHECK(cudaGraphAddNode(&ifNode, whileBodyGraph, &checkBoundsNode, 1,
                                &ifParams));

    // 获取 IF body graph 并添加 clamp kernel
    cudaGraph_t ifBodyGraph = ifParams.conditional.phGraph_out[0];

    cudaGraphNode_t clampNode;
    cudaGraphNodeParams clampParams = {};
    clampParams.type = cudaGraphNodeTypeKernel;
    clampParams.kernel.func = (void *)clamp_kernel;
    clampParams.kernel.gridDim = dim3(numBlocks);
    clampParams.kernel.blockDim = dim3(BLOCK_SIZE);
    clampParams.kernel.sharedMemBytes = 0;

    void *clampArgs[3] = {&d_V, &n_int, (void *)&MAX_VAL};
    clampParams.kernel.kernelParams = clampArgs;

    CUDA_CHECK(
        cudaGraphAddNode(&clampNode, ifBodyGraph, nullptr, 0, &clampParams));

    // -------------------------------------------------------------------
    // Node 4: Halve kernel
    // -------------------------------------------------------------------
    cudaGraphNode_t halveNode;
    cudaGraphNodeParams halveParams = {};
    halveParams.type = cudaGraphNodeTypeKernel;
    halveParams.kernel.func = (void *)halve_kernel;
    halveParams.kernel.gridDim = dim3(numBlocks);
    halveParams.kernel.blockDim = dim3(BLOCK_SIZE);
    halveParams.kernel.sharedMemBytes = 0;

    void *halveArgs[2] = {&d_V, &n_int};
    halveParams.kernel.kernelParams = halveArgs;

    CUDA_CHECK(
        cudaGraphAddNode(&halveNode, whileBodyGraph, &ifNode, 1, &halveParams));

    // -------------------------------------------------------------------
    // Node 5: Reduce sum (first stage)
    // -------------------------------------------------------------------
    cudaGraphNode_t reduceNode;
    cudaGraphNodeParams reduceParams = {};
    reduceParams.type = cudaGraphNodeTypeKernel;
    reduceParams.kernel.func = (void *)reduce_sum_kernel;
    reduceParams.kernel.gridDim = dim3(numBlocks);
    reduceParams.kernel.blockDim = dim3(BLOCK_SIZE);
    reduceParams.kernel.sharedMemBytes = 0;

    void *reduceArgs[3] = {&d_V, &n_int, &d_partial_sums};
    reduceParams.kernel.kernelParams = reduceArgs;

    CUDA_CHECK(cudaGraphAddNode(&reduceNode, whileBodyGraph, &halveNode, 1,
                                &reduceParams));

    // -------------------------------------------------------------------
    // Node 6: Final reduce and set WHILE condition
    // -------------------------------------------------------------------
    cudaGraphNode_t finalReduceNode;
    cudaGraphNodeParams finalReduceParams = {};
    finalReduceParams.type = cudaGraphNodeTypeKernel;
    finalReduceParams.kernel.func = (void *)final_reduce_and_set_while_handle;
    finalReduceParams.kernel.gridDim = dim3(1);
    finalReduceParams.kernel.blockDim = dim3(BLOCK_SIZE);
    finalReduceParams.kernel.sharedMemBytes = 0;

    void *finalReduceArgs[6] = {&d_partial_sums,  &numBlocks,
                                (void *)&EPSILON, &handle_while,
                                &d_sum,           &d_iteration_count};
    finalReduceParams.kernel.kernelParams = finalReduceArgs;

    CUDA_CHECK(cudaGraphAddNode(&finalReduceNode, whileBodyGraph, &reduceNode,
                                1, &finalReduceParams));

    // -------------------------------------------------------------------
    // 实例化 Graph
    // -------------------------------------------------------------------
    CUDA_CHECK(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
  }

  std::cout << "  Graph structure:\n";
  std::cout << "    WHILE Node (handle_while)\n";
  std::cout << "      └─ Body:\n";
  std::cout << "           ├─ reset_if_condition\n";
  std::cout << "           ├─ check_bounds_and_set_if_handle\n";
  std::cout << "           ├─ IF Node (handle_if)\n";
  std::cout << "           │    └─ Body: clamp_kernel\n";
  std::cout << "           ├─ halve_kernel\n";
  std::cout << "           ├─ reduce_sum_kernel\n";
  std::cout << "           └─ final_reduce_and_set_while_handle\n";
  std::cout << "\n";

  // ========================================================================
  // 5. 执行 Conditional Graph（只需一次 launch！）
  // ========================================================================
  std::cout << "Launching Conditional Graph (single launch)...\n";
  std::cout << "----------------------------------------\n";

  Timer total_timer;
  total_timer.start();

  // 🎉 整个迭代过程只需这一次 launch！
  {
    NVTX_RANGE_COLOR("Single Graph Launch (All Iterations)", NvtxColor::Green);
    CUDA_CHECK(cudaGraphLaunch(graphExec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  total_timer.stop();

  // ========================================================================
  // 6. 获取结果
  // ========================================================================
  float h_sum;
  int h_iteration_count;
  int h_has_overflow;

  CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_iteration_count, d_iteration_count, sizeof(int),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_has_overflow, d_has_overflow, sizeof(int),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(
      cudaMemcpy(h_V.data(), d_V, N * sizeof(float), cudaMemcpyDeviceToHost));

  // ========================================================================
  // 7. 输出结果
  // ========================================================================
  std::cout << "  Graph executed entirely on GPU!\n";
  std::cout << "----------------------------------------\n\n";

  std::cout << "Results:\n";
  std::cout << "  Total iterations:    " << h_iteration_count << "\n";
  std::cout << "  Final sum:           " << std::scientific << h_sum << "\n";
  std::cout << "  Total time:          " << std::fixed << std::setprecision(2)
            << total_timer.elapsed_ms() << " ms\n";
  std::cout << "  Time per iteration:  " << std::fixed << std::setprecision(4)
            << total_timer.elapsed_ms() / h_iteration_count << " ms\n";
  std::cout << "\n";

  print_vector_stats(h_V, "Final");

  // ========================================================================
  // 8. 清理资源
  // ========================================================================
  CUDA_CHECK(cudaGraphExecDestroy(graphExec));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_V));
  CUDA_CHECK(cudaFree(d_partial_sums));
  CUDA_CHECK(cudaFree(d_sum));
  CUDA_CHECK(cudaFree(d_has_overflow));
  CUDA_CHECK(cudaFree(d_iteration_count));

  std::cout << "\n========================================\n";
  std::cout << "  Stage 4 Complete!\n";
  std::cout << "========================================\n";

  return 0;
}
