#pragma once

#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

/**
 * 初始化向量，填充随机浮点数
 * @param v 要初始化的向量
 * @param n 向量大小
 * @param min_val 最小值
 * @param max_val 最大值
 * @param seed 随机种子（默认42，保证可重复性）
 */
inline void init_vector(std::vector<float> &v, size_t n,
                        float min_val = -100.0f, float max_val = 100.0f,
                        unsigned int seed = 42) {
  v.resize(n);
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(min_val, max_val);

  for (size_t i = 0; i < n; ++i) {
    v[i] = dist(gen);
  }
}

/**
 * 计算向量所有元素绝对值之和
 */
inline float compute_abs_sum(const std::vector<float> &v) {
  float sum = 0.0f;
  for (const auto &x : v) {
    sum += std::fabs(x);
  }
  return sum;
}

/**
 * 检查是否有元素超过指定上限
 */
inline bool has_overflow(const std::vector<float> &v, float max_val) {
  for (const auto &x : v) {
    if (std::fabs(x) > max_val) {
      return true;
    }
  }
  return false;
}

/**
 * 裁剪向量元素到指定范围 [-max_val, max_val]
 */
inline void clamp_vector(std::vector<float> &v, float max_val) {
  for (auto &x : v) {
    if (x > max_val)
      x = max_val;
    else if (x < -max_val)
      x = -max_val;
  }
}

/**
 * 将向量每个元素除以2
 */
inline void halve_vector(std::vector<float> &v) {
  for (auto &x : v) {
    x /= 2.0f;
  }
}

/**
 * 打印向量统计信息
 */
inline void print_vector_stats(const std::vector<float> &v,
                               const std::string &name = "Vector") {
  if (v.empty()) {
    std::cout << name << ": empty\n";
    return;
  }

  float min_val = v[0], max_val = v[0], sum = 0.0f;
  for (const auto &x : v) {
    min_val = std::min(min_val, x);
    max_val = std::max(max_val, x);
    sum += std::fabs(x);
  }

  std::cout << std::fixed << std::setprecision(4);
  std::cout << name << " stats:\n"
            << "  Size: " << v.size() << "\n"
            << "  Min:  " << min_val << "\n"
            << "  Max:  " << max_val << "\n"
            << "  Sum(|x|): " << sum << "\n";
}
