#pragma once

/**
 * NVTX (NVIDIA Tools Extension) 辅助工具
 * 用于在 Nsight Systems 中标记代码区间
 */

#include <nvtx3/nvToolsExt.h>
#include <string>

// ============================================================================
// 预定义颜色（在 Nsight Systems 中更容易区分）
// ============================================================================

namespace NvtxColor {
constexpr uint32_t Green = 0xFF00FF00;
constexpr uint32_t Blue = 0xFF0000FF;
constexpr uint32_t Yellow = 0xFFFFFF00;
constexpr uint32_t Purple = 0xFFFF00FF;
constexpr uint32_t Cyan = 0xFF00FFFF;
constexpr uint32_t Orange = 0xFFFF8000;
constexpr uint32_t Red = 0xFFFF0000;
constexpr uint32_t White = 0xFFFFFFFF;
} // namespace NvtxColor

// ============================================================================
// NVTX Range 辅助函数
// ============================================================================

/**
 * 开始一个带颜色的 NVTX Range
 */
inline void nvtxRangePushColor(const char *name, uint32_t color) {
  nvtxEventAttributes_t attr = {0};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = color;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = name;
  nvtxRangePushEx(&attr);
}

/**
 * 开始一个 NVTX Range（简单版本）
 */
inline void nvtxRangePushSimple(const char *name) { nvtxRangePush(name); }

/**
 * 结束当前 NVTX Range
 */
inline void nvtxRangePopSimple() { nvtxRangePop(); }

/**
 * 标记一个瞬时事件
 */
inline void nvtxMarkEvent(const char *name) { nvtxMarkA(name); }

// ============================================================================
// RAII 风格的 NVTX Range
// ============================================================================

class NvtxRange {
public:
  explicit NvtxRange(const char *name) { nvtxRangePush(name); }

  NvtxRange(const char *name, uint32_t color) {
    nvtxRangePushColor(name, color);
  }

  ~NvtxRange() { nvtxRangePop(); }

  // 禁止拷贝
  NvtxRange(const NvtxRange &) = delete;
  NvtxRange &operator=(const NvtxRange &) = delete;
};

// ============================================================================
// 便捷宏
// ============================================================================

// 创建一个作用域范围的 NVTX Range
#define NVTX_RANGE(name) NvtxRange _nvtx_range_##__LINE__(name)
#define NVTX_RANGE_COLOR(name, color)                                          \
  NvtxRange _nvtx_range_##__LINE__(name, color)

// 函数范围标记
#define NVTX_FUNC() NVTX_RANGE(__FUNCTION__)
