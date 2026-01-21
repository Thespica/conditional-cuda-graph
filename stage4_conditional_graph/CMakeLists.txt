cmake_minimum_required(VERSION 3.18)

# Stage 4: Conditional Graph 版本
add_executable(stage4_conditional_graph main.cu)

# 包含 common 目录
target_include_directories(stage4_conditional_graph PRIVATE ${CMAKE_SOURCE_DIR}/common)

# 设置 C++ 和 CUDA 标准
set_target_properties(stage4_conditional_graph PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION ON
)

# CUDA 架构（Conditional Nodes 需要 CC 7.0+）
set_target_properties(stage4_conditional_graph PROPERTIES
    CUDA_ARCHITECTURES "70;75;80;86;89;90"
)

# 编译选项
# 注意：cudaGraphSetConditional 需要 --extended-lambda 或 relocatable device code
target_compile_options(stage4_conditional_graph PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --expt-relaxed-constexpr
        -rdc=true
        -lineinfo
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Debug>:-G -g>
    >
)

# 链接 cudadevrt 和 NVTX
find_library(NVTX_LIBRARY nvToolsExt HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}/../lib64)
if(NVTX_LIBRARY)
    target_link_libraries(stage4_conditional_graph PRIVATE cudadevrt ${NVTX_LIBRARY})
else()
    target_link_libraries(stage4_conditional_graph PRIVATE cudadevrt)
endif()
