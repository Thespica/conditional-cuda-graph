/**
 * 阶段1：CPU 基础版本
 *
 * 问题：带边界检查的迭代收敛
 * - 给定向量 V[N]，反复迭代直到收敛
 * - 每次迭代：检查超限 -> (可选)裁剪 -> 缩放 -> 计算sum
 *
 * 学习目标：
 * - 理解问题逻辑
 * - 建立性能基准
 * - 熟悉 while 循环和 if 分支的控制流
 */

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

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

// ============================================================================
// 主程序
// ============================================================================

int main() {
  std::cout << "========================================\n";
  std::cout << "  Stage 1: CPU Baseline Version\n";
  std::cout << "========================================\n\n";

  // 打印配置
  std::cout << "Configuration:\n";
  std::cout << "  Vector size (N):     " << N << "\n";
  std::cout << "  Clamp threshold:     " << MAX_VAL << "\n";
  std::cout << "  Convergence epsilon: " << EPSILON << "\n";
  std::cout << "  Init range:          [" << INIT_MIN << ", " << INIT_MAX
            << "]\n";
  std::cout << "\n";

  // ========================================================================
  // 1. 初始化向量
  // ========================================================================
  std::cout << "Initializing vector...\n";
  std::vector<float> V;
  {
    ScopedTimer timer("Init");
    init_vector(V, N, INIT_MIN, INIT_MAX);
  }

  // 打印初始状态
  print_vector_stats(V, "Initial");
  std::cout << "\n";

  // ========================================================================
  // 2. 迭代循环直到收敛
  // ========================================================================
  std::cout << "Starting iteration loop...\n";
  std::cout << "----------------------------------------\n";

  Timer total_timer;
  total_timer.start();

  int iteration = 0;
  int clamp_count = 0;
  float sum = compute_abs_sum(V);

  // WHILE 循环：迭代直到收敛
  while (sum >= EPSILON) {
    iteration++;

    // IF 分支：检查是否有超限元素
    if (has_overflow(V, MAX_VAL)) {
      clamp_vector(V, MAX_VAL);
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

    // 缩放操作：每个元素除以2
    halve_vector(V);

    // 计算新的 sum
    sum = compute_abs_sum(V);

    // 打印进度（前5次 + 每10次）
    if (iteration <= 5 || iteration % 10 == 0) {
      std::cout << "| sum = " << std::scientific << std::setprecision(4) << sum
                << "\n";
    }
  }

  total_timer.stop();

  // ========================================================================
  // 3. 输出结果
  // ========================================================================
  std::cout << "----------------------------------------\n\n";
  std::cout << "Results:\n";
  std::cout << "  Total iterations:    " << iteration << "\n";
  std::cout << "  Clamp operations:    " << clamp_count << "\n";
  std::cout << "  Final sum:           " << std::scientific << sum << "\n";
  std::cout << "  Total time:          " << std::fixed << std::setprecision(2)
            << total_timer.elapsed_ms() << " ms\n";
  std::cout << "  Time per iteration:  " << std::fixed << std::setprecision(4)
            << total_timer.elapsed_ms() / iteration << " ms\n";
  std::cout << "\n";

  // 打印最终状态
  print_vector_stats(V, "Final");

  std::cout << "\n========================================\n";
  std::cout << "  Stage 1 Complete!\n";
  std::cout << "========================================\n";

  return 0;
}
