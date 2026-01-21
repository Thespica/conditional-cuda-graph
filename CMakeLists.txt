cmake_minimum_required(VERSION 3.18)

project(learn_cuda_graph 
    VERSION 1.0.0
    DESCRIPTION "CUDA Conditional Node Learning Project"
    LANGUAGES CXX
)

# ============================================================================
# 全局设置
# ============================================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 默认构建类型
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# ============================================================================
# 检测 CUDA（可选，后续阶段需要）
# ============================================================================

include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    message(STATUS "CUDA found: ${CMAKE_CUDA_COMPILER}")
    message(STATUS "CUDA version: ${CMAKE_CUDA_COMPILER_VERSION}")
    set(CUDA_AVAILABLE TRUE)
else()
    message(STATUS "CUDA not found - only CPU stages will be built")
    set(CUDA_AVAILABLE FALSE)
endif()

# ============================================================================
# 添加子目录
# ============================================================================

# 阶段1：CPU 基础版本（始终构建）
add_subdirectory(stage1_cpu)

# 阶段2-4：需要 CUDA
if(CUDA_AVAILABLE)
    add_subdirectory(stage2_gpu_basic)
    # add_subdirectory(stage3_cuda_graph)
    # add_subdirectory(stage4_conditional_graph)
endif()

# ============================================================================
# 打印配置摘要
# ============================================================================

message(STATUS "")
message(STATUS "=== Build Configuration ===")
message(STATUS "  Project:      ${PROJECT_NAME}")
message(STATUS "  Version:      ${PROJECT_VERSION}")
message(STATUS "  Build type:   ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  CUDA:         ${CUDA_AVAILABLE}")
message(STATUS "")
