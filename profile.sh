#!/bin/bash

# ============================================================================
# CUDA Conditional Node Learning Project - Nsight Systems Profiling Script
# 
# 使用 nsys 捕获三个 CUDA 程序的性能数据
# 结果保存在 profiling 目录
# ============================================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color
BOLD='\033[1m'

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
PROFILE_DIR="${SCRIPT_DIR}/profiling"

# 时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# 默认参数
GPU_ID=0
FORCE_OVERWRITE=false

# 解析命令行参数
while getopts "g:fh" opt; do
    case $opt in
        g) GPU_ID=$OPTARG ;;
        f) FORCE_OVERWRITE=true ;;
        h)
            echo "Usage: $0 [-g gpu_id] [-f]"
            echo "  -g: GPU device ID to use (default: 0)"
            echo "  -f: Force overwrite existing profile data"
            echo ""
            echo "Output: profiling/<timestamp>/ directory with .nsys-rep files"
            exit 0
            ;;
        *)
            echo "Invalid option. Use -h for help."
            exit 1
            ;;
    esac
done

# ============================================================================
# 辅助函数
# ============================================================================

print_header() {
    echo ""
    echo -e "${BOLD}${BLUE}============================================================================${NC}"
    echo -e "${BOLD}${BLUE}  $1${NC}"
    echo -e "${BOLD}${BLUE}============================================================================${NC}"
    echo ""
}

print_stage() {
    echo -e "${CYAN}▶ $1${NC}"
}

print_result() {
    echo -e "${GREEN}  ✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}  ⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}  ✗ $1${NC}"
}

# ============================================================================
# 检查环境
# ============================================================================

print_header "Nsight Systems Profiling"

# 检查 nsys 是否可用
if ! command -v nsys &> /dev/null; then
    print_error "nsys not found. Please install NVIDIA Nsight Systems."
    echo "  Download from: https://developer.nvidia.com/nsight-systems"
    exit 1
fi

NSYS_VERSION=$(nsys --version 2>&1 | head -1)
echo "Nsight Systems: $NSYS_VERSION"
echo "GPU Device ID: $GPU_ID"
echo "Timestamp: $TIMESTAMP"
echo ""

# 检查构建目录
if [ ! -d "${BUILD_DIR}" ]; then
    print_error "Build directory not found: ${BUILD_DIR}"
    echo "  Please run: mkdir build && cd build && cmake .. && make"
    exit 1
fi

# 创建 profiling 目录
OUTPUT_DIR="${PROFILE_DIR}/${TIMESTAMP}"
mkdir -p "${OUTPUT_DIR}"
print_result "Output directory: ${OUTPUT_DIR}"
echo ""

# ============================================================================
# 定义要 profile 的程序
# ============================================================================

declare -A PROGRAMS
PROGRAMS[stage2_gpu_basic]="${BUILD_DIR}/stage2_gpu_basic/stage2_gpu_basic"
PROGRAMS[stage3_cuda_graph]="${BUILD_DIR}/stage3_cuda_graph/stage3_cuda_graph"
PROGRAMS[stage4_conditional_graph]="${BUILD_DIR}/stage4_conditional_graph/stage4_conditional_graph"

# nsys 通用选项
NSYS_OPTS=(
    --trace=cuda,nvtx,osrt        # 追踪 CUDA API, NVTX 标记, OS 运行时
    --cuda-memory-usage=true      # 追踪 CUDA 内存使用
    --gpuctxsw=true               # GPU 上下文切换
    --force-overwrite=true        # 覆盖已存在的文件
    --stats=true                  # 生成统计摘要
)

# ============================================================================
# 运行 Profiling
# ============================================================================

print_header "Running Profiling"

for name in stage2_gpu_basic stage3_cuda_graph stage4_conditional_graph; do
    exe="${PROGRAMS[$name]}"
    
    if [ ! -f "$exe" ]; then
        print_warning "$name executable not found: $exe"
        continue
    fi
    
    print_stage "Profiling: $name"
    
    output_file="${OUTPUT_DIR}/${name}"
    
    # 运行 nsys profile
    echo "  Command: nsys profile ${NSYS_OPTS[*]} -o ${output_file} ${exe}"
    echo ""
    
    CUDA_VISIBLE_DEVICES=$GPU_ID nsys profile \
        "${NSYS_OPTS[@]}" \
        -o "${output_file}" \
        "${exe}" 2>&1 | sed 's/^/    /'
    
    if [ -f "${output_file}.nsys-rep" ]; then
        print_result "Created: ${output_file}.nsys-rep"
        
        # 显示文件大小
        file_size=$(du -h "${output_file}.nsys-rep" | cut -f1)
        echo "    File size: $file_size"
    else
        print_error "Failed to create profile for $name"
    fi
    
    echo ""
done

# ============================================================================
# 生成汇总信息
# ============================================================================

print_header "Profiling Complete"

echo "Profile files saved to: ${OUTPUT_DIR}"
echo ""
echo "Files created:"
ls -lh "${OUTPUT_DIR}"/*.nsys-rep 2>/dev/null | awk '{print "  " $9 " (" $5 ")"}'
echo ""

# 生成一个简要的 README
cat > "${OUTPUT_DIR}/README.md" << EOF
# Nsight Systems Profiling Results

**Date**: $(date)
**GPU**: Device $GPU_ID
**Nsight Systems**: $NSYS_VERSION

## Files

| File | Description |
|------|-------------|
| stage2_gpu_basic.nsys-rep | GPU Basic version - Kernel launches per iteration |
| stage3_cuda_graph.nsys-rep | CUDA Graph version - Graph launches per iteration |
| stage4_conditional_graph.nsys-rep | Conditional Graph - Single graph launch |

## How to View

1. Open with Nsight Systems GUI:
   \`\`\`bash
   nsys-ui ${OUTPUT_DIR}/<filename>.nsys-rep
   \`\`\`

2. Or generate text report:
   \`\`\`bash
   nsys stats ${OUTPUT_DIR}/<filename>.nsys-rep
   \`\`\`

## Key Things to Look For

### Stage 2 (GPU Basic)
- Multiple kernel launches per iteration
- cudaMemcpy operations between iterations

### Stage 3 (CUDA Graph)
- cudaGraphLaunch calls per iteration
- Reduced kernel launch overhead

### Stage 4 (Conditional Graph)
- **Single** cudaGraphLaunch for entire computation
- No cudaMemcpy during iteration loop
- Look for "Conditional Node" execution
EOF

print_result "Created ${OUTPUT_DIR}/README.md"
echo ""

# ============================================================================
# 使用提示
# ============================================================================

print_header "Next Steps"

cat << EOF
To view the profiles:

1. Open in Nsight Systems GUI:
   ${CYAN}nsys-ui ${OUTPUT_DIR}/stage4_conditional_graph.nsys-rep${NC}

2. Generate text statistics:
   ${CYAN}nsys stats ${OUTPUT_DIR}/stage4_conditional_graph.nsys-rep${NC}

3. Compare all three profiles:
   - Open nsys-ui
   - File → Open → Select all three .nsys-rep files
   - Compare timeline and statistics side by side

Key metrics to compare:
- Total GPU execution time
- Number of kernel launches
- Number of cudaMemcpy calls
- Graph launch overhead
EOF

echo ""
echo -e "${BOLD}Profiling completed!${NC}"
echo ""
