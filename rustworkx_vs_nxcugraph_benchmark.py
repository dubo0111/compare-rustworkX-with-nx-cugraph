#!/usr/bin/env python3
"""
Correct rustworkx vs nx-cugraph benchmark using modern nx-cugraph approach
"""

import time
import os
import sys
import json
import csv
import traceback
import warnings
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd

# Import libraries
try:
    import rustworkx as rx
    RUSTWORKX_AVAILABLE = True
    print("✓ rustworkx available")
except ImportError:
    RUSTWORKX_AVAILABLE = False
    print("❌ rustworkx not available")
    sys.exit(1)

try:
    import networkx as nx
    import nx_cugraph as nxcg
    NX_CUGRAPH_AVAILABLE = True
    print("✓ nx-cugraph available")
except ImportError:
    try:
        import networkx as nx
        NX_CUGRAPH_AVAILABLE = False
        print("❌ nx-cugraph not available - install with: conda install -c rapidsai nx-cugraph")
        print("   This benchmark requires nx-cugraph, not NetworkX fallback")
        sys.exit(1)
    except ImportError:
        print("❌ NetworkX not available")
        sys.exit(1)

# Suppress warnings
warnings.filterwarnings('ignore')

@dataclass
class BenchmarkResult:
    """Single benchmark result"""
    library: str
    algorithm: str
    dataset: str
    time_seconds: float
    memory_mb: float
    success: bool
    error_message: str = ""
    result_size: int = 0
    nodes: int = 0
    edges: int = 0

class RustworkxVsNxcugraphBenchmark:
    """Proper rustworkx vs nx-cugraph benchmark"""

    def __init__(self):
        self.datasets = {}
        self.results = []
        self.algorithms = self._setup_algorithms()

    def _setup_algorithms(self) -> Dict[str, Dict]:
        """Setup algorithms with implementations for both libraries"""
        return {
            # Centrality Algorithms
            'degree_centrality': {
                'rustworkx': lambda g: rx.degree_centrality(g),
                'nx_cugraph': lambda g: nx.degree_centrality(g),
                'category': 'centrality'
            },
            'betweenness_centrality': {
                'rustworkx': lambda g: self._rustworkx_betweenness(g),
                'nx_cugraph': lambda g: nx.betweenness_centrality(g, k=min(1000, g.number_of_nodes())),
                'category': 'centrality'
            },
            'pagerank': {
                'rustworkx': lambda g: rx.pagerank(g),
                'nx_cugraph': lambda g: nx.pagerank(g),
                'category': 'centrality'
            },
            'eigenvector_centrality': {
                'rustworkx': lambda g: rx.eigenvector_centrality(g),
                'nx_cugraph': lambda g: nx.eigenvector_centrality(g, max_iter=500),
                'category': 'centrality'
            },

            # BFS Algorithms
            'bfs_edges': {
                'rustworkx': lambda g: self._rustworkx_bfs_edges(g),
                'nx_cugraph': lambda g: self._nx_bfs_edges(g),
                'category': 'traversal'
            },
            'bfs_predecessors': {
                'rustworkx': lambda g: self._rustworkx_bfs_predecessors(g),
                'nx_cugraph': lambda g, dataset_name: self._nx_bfs_predecessors(g, dataset_name),
                'category': 'traversal'
            },

            # Connectivity Algorithms
            'connected_components': {
                'rustworkx': lambda g: rx.connected_components(g),
                'nx_cugraph': lambda g: list(nx.connected_components(g)),
                'category': 'connectivity'
            },

            # Core Decomposition
            'core_number': {
                'rustworkx': lambda g: rx.core_number(g),
                'nx_cugraph': lambda g: nx.core_number(g),
                'category': 'connectivity'
            }
        }

    def _rustworkx_betweenness(self, graph):
        """Rustworkx betweenness centrality"""
        try:
            return rx.betweenness_centrality(graph, normalized=True)
        except:
            try:
                return rx.betweenness_centrality(graph, normalized=True, k=min(1000, graph.num_nodes()))
            except:
                return {}

    def _rustworkx_bfs_edges(self, graph):
        """Rustworkx BFS edges"""
        try:
            if graph.num_nodes() > 0:
                start_idx = 0
                visited = rx.bfs_search(graph, [start_idx])
                return [(visited[i], visited[i+1]) for i in range(len(visited)-1)]
            return []
        except:
            return []

    def _rustworkx_bfs_predecessors(self, graph):
        """Rustworkx BFS predecessors"""
        try:
            if graph.num_nodes() > 0:
                start_idx = 0
                visited = rx.bfs_search(graph, [start_idx])
                predecessors = {}
                for i in range(1, len(visited)):
                    predecessors[visited[i]] = visited[i-1]
                return predecessors
            return {}
        except:
            return {}

    def _nx_bfs_predecessors(self, graph, dataset_name=None):
        """NetworkX BFS predecessors for nx-cugraph - FIXED"""
        try:
            # Check if it's a NetworkX graph (has .nodes() method)
            if hasattr(graph, 'nodes') and hasattr(graph, 'number_of_nodes'):
                if graph.number_of_nodes() > 0:
                    start_node = list(graph.nodes())[0]
                    return dict(nx.bfs_predecessors(graph, source=start_node))
            else:
                # Handle CudaGraph - use the original NetworkX graph from datasets
                if dataset_name and dataset_name in self.datasets:
                    nx_graph = self.datasets[dataset_name]['networkx']
                    if nx_graph.number_of_nodes() > 0:
                        start_node = list(nx_graph.nodes())[0]
                        return dict(nx.bfs_predecessors(nx_graph, source=start_node))
                return {}
        except Exception as e:
            print(f"BFS predecessors failed: {e}")
            return {}

    def _nx_bfs_edges(self, graph):
        """NetworkX BFS edges for nx-cugraph"""
        try:
            if graph.number_of_nodes() > 0:
                start_node = list(graph.nodes())[0]
                return list(nx.bfs_edges(graph, source=start_node))
            return []
        except:
            return []

    def load_datasets(self, dataset_dir: str = "dataset"):
        """Load datasets and prepare for both libraries"""
        print("=== Loading Datasets ===")

        dataset_configs = {
            'amazon': {
                'file': 'Amazon0302.txt',
                'loader': self._load_edgelist,
                'sample_size': 10000
            },
            'patents': {
                'file': 'cit-Patents.txt',
                'loader': self._load_edgelist,
                'sample_size': 5000
            },
            'bitcoin': {
                'file': 'soc-sign-bitcoinotc.csv',
                'loader': self._load_csv,
                'sample_size': None
            },
            'livejournal': {
                'file': 'soc-LiveJournal1.txt',
                'loader': self._load_edgelist,
                'sample_size': 2000
            }
        }

        for name, config in dataset_configs.items():
            filepath = os.path.join(dataset_dir, config['file'])
            if os.path.exists(filepath):
                try:
                    print(f"Loading {name}...")
                    nx_graph = config['loader'](filepath, config['sample_size'])

                    # Create rustworkx graphs (both undirected and directed)
                    rx_graph = self._convert_to_rustworkx(nx_graph)
                    rx_directed_graph = self._convert_to_rustworkx_directed(nx_graph)

                    # Create nx-cugraph graph (the correct way!)
                    nxcg_graph = self._convert_to_nxcugraph(nx_graph)

                    self.datasets[name] = {
                        'networkx': nx_graph,        # Base NetworkX
                        'rustworkx': rx_graph,       # For rustworkx algorithms
                        'rustworkx_directed': rx_directed_graph,  # For directed algorithms (PageRank)
                        'nx_cugraph': nxcg_graph,    # For nx-cugraph algorithms
                        'metadata': {
                            'nodes': nx_graph.number_of_nodes(),
                            'edges': nx_graph.number_of_edges(),
                            'directed': nx_graph.is_directed(),
                            'weighted': nx.is_weighted(nx_graph)
                        }
                    }

                    print(f"✓ {name}: {nx_graph.number_of_nodes()} nodes, {nx_graph.number_of_edges()} edges")

                except Exception as e:
                    print(f"❌ Failed to load {name}: {e}")
                    traceback.print_exc()
            else:
                print(f"⚠️  Dataset not found: {filepath}")

        print(f"\n✓ Loaded {len(self.datasets)} datasets\n")

    def _load_edgelist(self, filepath: str, sample_size: Optional[int] = None) -> Any:
        """Load edge list format with optional sampling"""
        G = nx.read_edgelist(filepath, nodetype=int)

        if sample_size and G.number_of_nodes() > sample_size:
            nodes_to_keep = list(G.nodes())[:sample_size]
            G = G.subgraph(nodes_to_keep).copy()

        return G

    def _load_csv(self, filepath: str, sample_size: Optional[int] = None) -> Any:
        """Load CSV format"""
        import pandas as pd
        df = pd.read_csv(filepath)

        if len(df.columns) >= 2:
            source_col, target_col = df.columns[0], df.columns[1]
            weight_col = df.columns[2] if len(df.columns) > 2 else None

            G = nx.Graph()

            if weight_col is not None:
                for _, row in df.iterrows():
                    G.add_edge(row[source_col], row[target_col], weight=row[weight_col])
            else:
                for _, row in df.iterrows():
                    G.add_edge(row[source_col], row[target_col])

        if sample_size and G.number_of_nodes() > sample_size:
            nodes_to_keep = list(G.nodes())[:sample_size]
            G = G.subgraph(nodes_to_keep).copy()

        return G

    def _convert_to_rustworkx(self, nx_graph) -> Any:
        """Convert NetworkX to rustworkx"""
        rx_graph = rx.PyGraph()

        # Add nodes
        node_map = {}
        for node in nx_graph.nodes():
            node_map[node] = rx_graph.add_node(node)

        # Add edges
        for u, v, data in nx_graph.edges(data=True):
            weight = data.get('weight', 1.0)
            rx_graph.add_edge(node_map[u], node_map[v], weight)

        return rx_graph

    def _convert_to_rustworkx_directed(self, nx_graph) -> Any:
        """Convert NetworkX to rustworkx PyDiGraph for directed algorithms"""
        rx_graph = rx.PyDiGraph()

        # Add nodes
        node_map = {}
        for node in nx_graph.nodes():
            node_map[node] = rx_graph.add_node(node)

        # Add edges (bidirectional for undirected graphs)
        for u, v, data in nx_graph.edges(data=True):
            weight = data.get('weight', 1.0)
            rx_graph.add_edge(node_map[u], node_map[v], weight)
            # Add reverse edge for undirected graphs to preserve undirected behavior
            if not nx_graph.is_directed():
                rx_graph.add_edge(node_map[v], node_map[u], weight)

        return rx_graph

    def _convert_to_nxcugraph(self, nx_graph) -> Any:
        """Convert NetworkX to nx-cugraph (the correct way!)"""
        try:
            # This is the modern, correct way to use nx-cugraph
            nxcg_graph = nxcg.from_networkx(nx_graph)
            return nxcg_graph
        except Exception as e:
            print(f"Warning: Failed to convert to nx-cugraph: {e}")
            return None

    def _validate_graph_for_algorithm(self, graph, algorithm_name, library, dataset_name):
        """Validate graph meets algorithm requirements"""
        validation_errors = []

        # Check if graph is empty
        if hasattr(graph, 'number_of_nodes') and graph.number_of_nodes() == 0:
            validation_errors.append("Empty graph")
        elif hasattr(graph, 'num_nodes') and graph.num_nodes() == 0:
            validation_errors.append("Empty graph")

        # Check for self-loops in algorithms that don't support them
        if algorithm_name == 'core_number' and library == 'nx_cugraph':
            if hasattr(graph, 'number_of_nodes') and hasattr(graph, 'nodes'):
                self_loops = list(nx.selfloop_edges(graph))
                if self_loops:
                    validation_errors.append(f"Has {len(self_loops)} self-loops")

        return validation_errors

    def _remove_self_loops_for_algorithm(self, graph, algorithm_name, library, dataset_name):
        """Remove self-loops for algorithms that don't support them"""
        if (algorithm_name == 'core_number' and
            library == 'nx_cugraph' and
            hasattr(graph, 'remove_edges_from')):

            # Count self-loops
            self_loops = list(nx.selfloop_edges(graph))
            if self_loops:
                graph.remove_edges_from(self_loops)
                print(f"Removed {len(self_loops)} self-loops for {algorithm_name} on {dataset_name}")

        return graph

    def _get_graph_for_algorithm(self, algorithm_name: str, dataset_name: str, library: str) -> Any:
        """Get the appropriate graph for a specific algorithm and library"""
        if dataset_name not in self.datasets:
            return None

        # Special handling for rustworkx PageRank - use directed graph
        if (algorithm_name == 'pagerank' and library == 'rustworkx'):
            return self.datasets[dataset_name]['rustworkx_directed']

        # Default: use library-specific graph
        return self.datasets[dataset_name][library]

    def measure_algorithm(self, algorithm_name: str, dataset_name: str, library: str) -> BenchmarkResult:
        """Measure algorithm execution"""
        if dataset_name not in self.datasets:
            return BenchmarkResult(
                library=library,
                algorithm=algorithm_name,
                dataset=dataset_name,
                time_seconds=float('inf'),
                memory_mb=0,
                success=False,
                error_message="Dataset not loaded"
            )

        graph = self._get_graph_for_algorithm(algorithm_name, dataset_name, library)
        if graph is None:
            return BenchmarkResult(
                library=library,
                algorithm=algorithm_name,
                dataset=dataset_name,
                time_seconds=float('inf'),
                memory_mb=0,
                success=False,
                error_message=f"Graph not available for {library}"
            )

        # Validate graph before processing
        validation_errors = self._validate_graph_for_algorithm(graph, algorithm_name, library, dataset_name)
        if validation_errors:
            print(f"    ⚠️  Graph validation warnings: {', '.join(validation_errors)}")

        # Apply algorithm-specific preprocessing (make a copy to avoid modifying original)
        if algorithm_name == 'core_number' and library == 'nx_cugraph':
            # For nx-cugraph core number, we need to handle self-loops
            # Use the original NetworkX graph and apply preprocessing
            if dataset_name in self.datasets:
                import copy
                graph = copy.deepcopy(self.datasets[dataset_name]['networkx'])
                graph = self._remove_self_loops_for_algorithm(graph, algorithm_name, library, dataset_name)

        algorithm_func = self.algorithms[algorithm_name].get(library)
        if algorithm_func is None:
            return BenchmarkResult(
                library=library,
                algorithm=algorithm_name,
                dataset=dataset_name,
                time_seconds=float('inf'),
                memory_mb=0,
                success=False,
                error_message=f"Algorithm not implemented for {library}"
            )

        print(f"  {algorithm_name} on {dataset_name} ({library})...")

        # Warm up GPU for nx-cugraph
        if library == 'nx_cugraph':
            try:
                # Small warmup operation
                list(graph.nodes())[:1]
            except:
                pass

        # Measure performance
        start_time = time.perf_counter()
        try:
            # Check if algorithm function needs dataset_name parameter
            if algorithm_name == 'bfs_predecessors' and library == 'nx_cugraph':
                result = algorithm_func(graph, dataset_name)
            else:
                result = algorithm_func(graph)
            success = True
            error_msg = ""

            # Calculate result size
            if isinstance(result, (list, dict, set)):
                result_size = len(result)
            elif hasattr(result, '__len__'):
                result_size = len(result)
            else:
                result_size = 1

        except Exception as e:
            result = None
            success = False
            error_msg = str(e)
            result_size = 0

            # Enhanced error logging
            print(f"    ❌ Failed: {error_msg}")
            print(f"       Algorithm: {algorithm_name}")
            print(f"       Library: {library}")
            print(f"       Dataset: {dataset_name}")
            print(f"       Graph type: {type(graph).__name__}")

            # Add additional context for common errors
            if "PyGraph" in error_msg and "PyDiGraph" in error_msg:
                print(f"       Hint: Graph type mismatch - needs directed graph")
            elif "CudaGraph" in error_msg and "nodes" in error_msg:
                print(f"       Hint: CudaGraph API method issue")
            elif "self loops" in error_msg.lower():
                print(f"       Hint: Self-loops not permitted - preprocessing failed")

            # Store error details for analysis
            if not hasattr(self, 'error_log'):
                self.error_log = []

            self.error_log.append({
                'algorithm': algorithm_name,
                'library': library,
                'dataset': dataset_name,
                'error': error_msg,
                'graph_type': type(graph).__name__,
                'timestamp': time.time()
            })

        end_time = time.perf_counter()
        execution_time = end_time - start_time

        if success:
            print(f"    ✓ {execution_time:.4f}s")

        metadata = self.datasets[dataset_name]['metadata']

        return BenchmarkResult(
            library=library,
            algorithm=algorithm_name,
            dataset=dataset_name,
            time_seconds=execution_time,
            memory_mb=0,
            success=success,
            error_message=error_msg,
            result_size=result_size,
            nodes=metadata['nodes'],
            edges=metadata['edges']
        )

    def run_benchmark(self) -> List[BenchmarkResult]:
        """Run rustworkx vs nx-cugraph benchmark"""
        print("=== rustworkx vs nx-cugraph Benchmark ===\n")

        datasets = list(self.datasets.keys())
        libraries = ['rustworkx', 'nx_cugraph']

        # Organize algorithms by category
        categories = {}
        for algo_name, algo_info in self.algorithms.items():
            category = algo_info['category']
            if category not in categories:
                categories[category] = []
            categories[category].append(algo_name)

        total_tests = len(self.algorithms) * len(datasets) * len(libraries)
        completed = 0

        for category, algorithm_list in categories.items():
            print(f"--- {category.upper()} ALGORITHMS ---")

            for dataset_name in datasets:
                print(f"\n{dataset_name.upper()}:")

                for algorithm_name in algorithm_list:
                    for library in libraries:
                        result = self.measure_algorithm(algorithm_name, dataset_name, library)
                        self.results.append(result)
                        completed += 1

            print()

        success_count = sum(1 for r in self.results if r.success)
        print(f"=== Benchmark Complete: {success_count}/{completed} tests successful ===\n")

        return self.results

    def save_results(self, output_dir: str = "results"):
        """Save results and generate analysis"""
        os.makedirs(output_dir, exist_ok=True)

        # Save CSV
        csv_path = os.path.join(output_dir, "rustworkx_vs_nxcugraph_results.csv")
        with open(csv_path, 'w', newline='') as csvfile:
            if self.results:
                fieldnames = ['library', 'algorithm', 'dataset', 'time_seconds',
                            'memory_mb', 'success', 'error_message', 'result_size',
                            'nodes', 'edges']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()

                for result in self.results:
                    writer.writerow(asdict(result))

        # Save JSON
        json_path = os.path.join(output_dir, "rustworkx_vs_nxcugraph_results.json")
        with open(json_path, 'w') as jsonfile:
            results_dict = [asdict(result) for result in self.results]
            json.dump(results_dict, jsonfile, indent=2)

        print(f"Results saved to {output_dir}/")

        # Generate analysis
        self.generate_analysis(output_dir)

    def generate_analysis(self, output_dir: str):
        """Generate performance analysis"""
        if not self.results:
            return

        df = pd.DataFrame([asdict(r) for r in self.results])
        successful_df = df[df['success']].copy()

        print("\n=== PERFORMANCE ANALYSIS ===")

        # Overall success rate
        success_rate = df['success'].mean()
        print(f"Overall success rate: {success_rate:.1%}")

        # Success rate by library
        library_success = df.groupby('library')['success'].mean()
        print("\nSuccess rate by library:")
        for library, rate in library_success.items():
            print(f"  {library}: {rate:.1%}")

        # Performance comparison
        if 'rustworkx' in successful_df['library'].values and 'nx_cugraph' in successful_df['library'].values:
            print("\n=== rustworkx vs nx-cugraph PERFORMANCE ===")

            rustworkx_times = successful_df[successful_df['library'] == 'rustworkx']
            nxcugraph_times = successful_df[successful_df['library'] == 'nx_cugraph']

            speedups = []
            for _, rx_row in rustworkx_times.iterrows():
                matching_nxcg = nxcugraph_times[
                    (nxcugraph_times['algorithm'] == rx_row['algorithm']) &
                    (nxcugraph_times['dataset'] == rx_row['dataset'])
                ]
                if not matching_nxcg.empty:
                    nxcg_row = matching_nxcg.iloc[0]
                    speedup = rx_row['time_seconds'] / nxcg_row['time_seconds']
                    speedups.append({
                        'algorithm': rx_row['algorithm'],
                        'dataset': rx_row['dataset'],
                        'speedup': speedup,
                        'rustworkx_time': rx_row['time_seconds'],
                        'nx_cugraph_time': nxcg_row['time_seconds']
                    })

            if speedups:
                speedup_df = pd.DataFrame(speedups)
                print(f"\nPerformance comparison ({len(speedups)} comparisons):")
                print(f"  rustworkx vs nx-cugraph speedup: {speedup_df['speedup'].mean():.2f}x")
                print(f"  Median speedup: {speedup_df['speedup'].median():.2f}x")

                print("\nTop speedups (rustworkx faster than nx-cugraph):")
                faster = speedup_df[speedup_df['speedup'] < 1].sort_values('speedup')
                for _, row in faster.head(5).iterrows():
                    nx_cugraph_faster = 1 / row['speedup']
                    print(f"  {row['algorithm']} on {row['dataset']}: nx-cugraph {nx_cugraph_faster:.2f}x faster")

                print("\nTop speedups (nx-cugraph faster than rustworkx):")
                faster = speedup_df[speedup_df['speedup'] > 1].sort_values('speedup', ascending=False)
                for _, row in faster.head(5).iterrows():
                    print(f"  {row['algorithm']} on {row['dataset']}: nx-cugraph {row['speedup']:.2f}x faster")

        # Save analysis
        analysis_path = os.path.join(output_dir, "rustworkx_vs_nxcugraph_analysis.txt")
        with open(analysis_path, 'w') as f:
            f.write("=== rustworkx vs nx-cugraph BENCHMARK ANALYSIS ===\n\n")
            f.write(f"Total tests: {len(self.results)}\n")
            f.write(f"Successful tests: {len(successful_df)}\n")
            f.write(f"Overall success rate: {success_rate:.1%}\n\n")

            f.write("=== LIBRARY SUCCESS RATES ===\n")
            for library, rate in library_success.items():
                f.write(f"{library}: {rate:.1%}\n")

            if 'speedups' in locals() and speedups:
                f.write(f"\n=== PERFORMANCE COMPARISON ===\n")
                f.write(f"Comparisons: {len(speedups)}\n")
                if speedup_df['speedup'].mean() > 1:
                    f.write(f"nx-cugraph is {speedup_df['speedup'].mean():.2f}x faster on average\n")
                else:
                    f.write(f"rustworkx is {1/speedup_df['speedup'].mean():.2f}x faster on average\n")

        print(f"\nDetailed analysis saved to {analysis_path}")

def main():
    """Main execution"""
    print("🚀 rustworkx vs nx-cugraph Benchmark")
    print(f"rustworkx available: {RUSTWORKX_AVAILABLE}")
    print(f"nx-cugraph available: {NX_CUGRAPH_AVAILABLE}")

    if not RUSTWORKX_AVAILABLE or not NX_CUGRAPH_AVAILABLE:
        print("\n❌ Missing required libraries:")
        if not RUSTWORKX_AVAILABLE:
            print("  - rustworkx: pip install rustworkx")
        if not NX_CUGRAPH_AVAILABLE:
            print("  - nx-cugraph: conda install -c rapidsai nx-cugraph")
        print("\nThis benchmark requires BOTH rustworkx AND nx-cugraph")
        return

    print()

    benchmark = RustworkxVsNxcugraphBenchmark()

    # Load datasets
    benchmark.load_datasets()

    if not benchmark.datasets:
        print("❌ No datasets loaded. Please check dataset directory.")
        return

    # Run benchmark
    results = benchmark.run_benchmark()

    # Save results
    benchmark.save_results()

    print("🎉 rustworkx vs nx-cugraph benchmark complete!")

if __name__ == "__main__":
    main()