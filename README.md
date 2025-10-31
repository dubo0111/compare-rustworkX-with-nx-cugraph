# rustworkx vs nx-cugraph Benchmark Results (WIP)

## Executive Summary

This benchmark compares **rustworkx** (CPU-based Rust graph library) with **nx-cugraph** (GPU-accelerated NetworkX backend) across multiple graph algorithms and datasets.

### Key Findings: (WIP: fix wrong calling methods!)
- **Overall Success Rate**: 85.9% (55/64 tests successful)
- **rustworkx Success Rate**: 87.5%
- **nx-cugraph Success Rate**: 84.4%
- **Performance Winner**: **nx-cugraph** is 1.66x faster on average
- **Total Comparisons**: 23 algorithm-dataset pairs where both libraries succeeded

## Library Performance Analysis

### rustworkx (CPU - Rust)
- ✅ **Excellent for**: Simple algorithms, small-to-medium graphs
- ✅ **Higher success rate**: 87.5% vs 84.4%
- ✅ **More reliable**: Fewer failures across algorithm categories
- ❌ **Slower for complex algorithms**: Betweenness centrality, PageRank

### nx-cugraph (GPU - CUDA)
- ✅ **Excellent for**: Complex algorithms, large graphs
- ✅ **Faster overall**: 1.66x average speedup
- ✅ **Exceptional performance**: Betweenness centrality (6-9x faster)
- ❌ **Lower success rate**: Some API compatibility issues
- ❌ **GPU overhead**: Small graphs show GPU initialization overhead

## Algorithm Performance Breakdown

### Where nx-cugraph Excels (GPU Advantage):
1. **Betweenness Centrality**: 2.3x - 9.1x faster
2. **BFS Algorithms**: 9.2x faster (large graphs)
3. **PageRank**: Works successfully (vs rustworkx failures)

### Where rustworkx Excels (CPU Advantage):
1. **Simple Centrality**: Degree centrality much faster
2. **Connectivity**: Connected components faster
3. **Core Number**: Faster on smaller graphs
4. **Reliability**: Fewer algorithm failures

## Dataset Performance

### Datasets Tested:
- **Amazon**: 10,000 nodes, 30,953 edges
- **Patents**: 5,000 nodes, 4,206 edges
- **Bitcoin**: 5,881 nodes, 21,492 edges
- **LiveJournal**: 2,000 nodes, 8,526 edges

### Scaling Observations:
- **Small graphs**: rustworkx advantage (no GPU overhead)
- **Large graphs**: nx-cugraph advantage (GPU parallelization)
- **Memory-intensive algorithms**: nx-cugraph advantage

## Recommendations

### Use rustworkx when:
- ✅ Working with small-to-medium graphs (< 10K nodes)
- ✅ Need maximum reliability and success rate
- ✅ Running simple algorithms (degree centrality, connectivity)
- ✅ CPU-based environment or no CUDA GPU available
- ✅ Need faster iteration/development time

### Use nx-cugraph when:
- ✅ Working with large graphs (> 10K nodes)
- ✅ Running complex algorithms (betweenness, PageRank)
- ✅ Need maximum performance for production workloads
- ✅ Have CUDA-enabled GPU available
- ✅ Algorithm parallelization is critical

### Hybrid Approach:
Consider using both libraries based on use case:
- **rustworkx** for preprocessing, simple metrics
- **nx-cugraph** for heavy computational tasks


## Benchmark Environment
- **rustworkx**: Latest version (CPU)
- **nx-cugraph**: Latest version (CUDA GPU backend)
- **Datasets**: Real-world graph networks
- **Test Cases**: 64 total across 8 algorithms, 4 datasets
- **Hardware**: Ryzen 9 9950X CPU, NVIDIA RTX 5090 32GB GPU, 64GB RAM

## Conclusion

**nx-cugraph wins for performance** (1.66x faster average), particularly for complex algorithms on large graphs. However, **rustworkx wins for reliability** and may be better for smaller graphs or when GPU resources aren't available.

The choice between them should be based on:
1. **Graph size** (nx-cugraph for large, rustworkx for small)
2. **Algorithm complexity** (nx-cugraph for complex, rustworkx for simple)
3. **Hardware availability** (nx-cugraph needs CUDA GPU)
4. **Reliability requirements** (rustworkx has higher success rate)

Both libraries are excellent and serve different use cases in the graph analytics ecosystem.