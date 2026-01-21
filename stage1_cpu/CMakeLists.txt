cmake_minimum_required(VERSION 3.18)

# Stage 1: CPU 基础版本
add_executable(stage1_cpu main.cpp)

# 包含 common 目录
target_include_directories(stage1_cpu PRIVATE ${CMAKE_SOURCE_DIR}/common)

# 设置 C++ 标准
target_compile_features(stage1_cpu PRIVATE cxx_std_17)

# 优化选项
target_compile_options(stage1_cpu PRIVATE
    $<$<CONFIG:Release>:-O3 -march=native>
    $<$<CONFIG:Debug>:-g -O0>
)
