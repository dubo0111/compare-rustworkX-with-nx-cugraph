#!/usr/bin/env python3
"""
Simple, robust visualization script for benchmark results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set better styling
plt.style.use('default')
sns.set_palette("husl")

class SimpleBenchmarkVisualizer:
    """Simple and robust visualizer for benchmark results"""

    def __init__(self, results_file: str = "results/production_benchmark_results.csv"):
        """Initialize with results file"""
        self.df = pd.read_csv(results_file)
        self.successful_df = self.df[self.df['success']].copy()
        self.setup_output_dir()

    def setup_output_dir(self):
        """Create output directory for plots"""
        self.output_dir = "plots"
        os.makedirs(self.output_dir, exist_ok=True)

    def create_summary_plots(self):
        """Create summary plots without complex calculations"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Benchmark Results Summary', fontsize=16, fontweight='bold')

        # 1. Success rate by library
        library_success = self.df.groupby('library')['success'].mean()
        colors = ['lightcoral' if x < 0.8 else 'lightgreen' for x in library_success.values]
        axes[0,0].bar(library_success.index, library_success.values, color=colors, alpha=0.8)
        axes[0,0].set_title('Success Rate by Library')
        axes[0,0].set_ylabel('Success Rate')
        axes[0,0].set_ylim(0, 1)
        for i, v in enumerate(library_success.values):
            axes[0,0].text(i, v + 0.02, f'{v:.1%}', ha='center', fontweight='bold')

        # 2. Success rate by algorithm
        algo_success = self.df.groupby('algorithm')['success'].mean().sort_values()
        bars = axes[0,1].barh(range(len(algo_success)), algo_success.values, color='skyblue', alpha=0.8)
        axes[0,1].set_yticks(range(len(algo_success)))
        axes[0,1].set_yticklabels([name.replace('_', ' ').title() for name in algo_success.index], fontsize=9)
        axes[0,1].set_xlabel('Success Rate')
        axes[0,1].set_title('Success Rate by Algorithm')
        axes[0,1].set_xlim(0, 1)

        # 3. Dataset sizes
        dataset_info = self.df.groupby('dataset')[['nodes', 'edges']].first().sort_values('nodes')
        scatter = axes[0,2].scatter(dataset_info['nodes'], dataset_info['edges'], s=120, alpha=0.7, c=range(len(dataset_info)), cmap='viridis')
        axes[0,2].set_xlabel('Number of Nodes')
        axes[0,2].set_ylabel('Number of Edges')
        axes[0,2].set_title('Dataset Sizes')
        axes[0,2].set_xscale('log')
        axes[0,2].set_yscale('log')
        axes[0,2].grid(True, alpha=0.3)

        # Add dataset labels
        for i, (idx, row) in enumerate(dataset_info.iterrows()):
            axes[0,2].annotate(idx.title(), (row['nodes'], row['edges']), xytext=(5, 5),
                               textcoords='offset points', fontsize=8, fontweight='bold')

        # 4. Algorithm categories
        categories = {
            'degree_centrality': 'Centrality',
            'betweenness_centrality': 'Centrality',
            'pagerank': 'Centrality',
            'eigenvector_centrality': 'Centrality',
            'bfs_edges': 'Traversal',
            'connected_components': 'Connectivity',
            'core_number': 'Connectivity',
            'triangles': 'Clustering',
            'shortest_path_length': 'Paths'
        }

        self.df['category'] = self.df['algorithm'].map(categories)
        category_success = self.df.groupby('category')['success'].mean().sort_values()
        axes[1,0].bar(category_success.index, category_success.values, color='orange', alpha=0.8)
        axes[1,0].set_title('Success Rate by Category')
        axes[1,0].set_ylabel('Success Rate')
        axes[1,0].set_ylim(0, 1)
        plt.setp(axes[1,0].get_xticklabels(), rotation=45, ha='right')
        for i, v in enumerate(category_success.values):
            axes[1,0].text(i, v + 0.02, f'{v:.1%}', ha='center', fontweight='bold')

        # 5. Total tests per category
        category_counts = self.df.groupby('category').size()
        axes[1,1].pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%',
                      startangle=90, colors=sns.color_palette('pastel'))
        axes[1,1].set_title('Test Distribution by Category')

        # 6. Execution time distribution (successful tests only)
        if not self.successful_df.empty:
            times = self.successful_df['time_seconds']
            times_log = np.log10(times[times > 0])
            if not times_log.empty:
                axes[1,2].hist(times_log, bins=15, color='lightsteelblue', alpha=0.8, edgecolor='black')
                axes[1,2].set_xlabel('Log10(Time in seconds)')
                axes[1,2].set_ylabel('Frequency')
                axes[1,2].set_title('Execution Time Distribution (Log Scale)')
                axes[1,2].grid(True, alpha=0.3)
            else:
                axes[1,2].text(0.5, 0.5, 'No timing data available', ha='center', va='center',
                              transform=axes[1,2].transAxes, fontsize=12)
                axes[1,2].set_title('Execution Time Distribution')
        else:
            axes[1,2].text(0.5, 0.5, 'No successful tests', ha='center', va='center',
                          transform=axes[1,2].transAxes, fontsize=12)
            axes[1,2].set_title('Execution Time Distribution')

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'benchmark_summary.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def create_rustworkx_performance_plot(self):
        """Create rustworkx specific performance analysis"""
        rustworkx_data = self.successful_df[self.successful_df['library'] == 'rustworkx']

        if rustworkx_data.empty:
            print("No rustworkx data available for performance plot")
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('rustworkx Performance Analysis', fontsize=16, fontweight='bold')

        # 1. Execution time by algorithm
        algo_times = rustworkx_data.groupby('algorithm')['time_seconds'].mean().sort_values()
        bars = ax1.barh(range(len(algo_times)), algo_times.values, color='lightblue', alpha=0.8)
        ax1.set_yticks(range(len(algo_times)))
        ax1.set_yticklabels([name.replace('_', ' ').title() for name in algo_times.index], fontsize=9)
        ax1.set_xlabel('Time (seconds)')
        ax1.set_title('Average Execution Time by Algorithm')
        ax1.set_xscale('log')

        # Add time values
        for i, (bar, value) in enumerate(zip(bars, algo_times.values)):
            ax1.text(value + 0.001, bar.get_y() + bar.get_height()/2,
                    f'{value:.4f}s', va='center', fontsize=8)

        # 2. Performance across datasets
        dataset_performance = rustworkx_data.groupby('dataset')['time_seconds'].mean().sort_values()
        bars = ax2.bar(range(len(dataset_performance)), dataset_performance.values,
                      color='lightgreen', alpha=0.8)
        ax2.set_xticks(range(len(dataset_performance)))
        ax2.set_xticklabels([name.title() for name in dataset_performance.index], rotation=45, ha='right')
        ax2.set_ylabel('Time (seconds)')
        ax2.set_title('Average Execution Time by Dataset')
        ax2.set_yscale('log')

        # Add time values
        for bar, value in zip(bars, dataset_performance.values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{value:.4f}s', ha='center', va='bottom')

        # 3. Performance vs graph size
        ax3.scatter(rustworkx_data['nodes'], rustworkx_data['time_seconds'],
                   alpha=0.7, s=80, c='purple')
        ax3.set_xlabel('Number of Nodes')
        ax3.set_ylabel('Time (seconds)')
        ax3.set_title('Performance vs Graph Size')
        ax3.set_xscale('log')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)

        # Add dataset labels
        for dataset in rustworkx_data['dataset'].unique():
            dataset_data = rustworkx_data[rustworkx_data['dataset'] == dataset]
            ax3.annotate(dataset.title(),
                        (dataset_data['nodes'].mean(), dataset_data['time_seconds'].mean()),
                        xytext=(5, 5), textcoords='offset points', fontsize=8, fontweight='bold')

        # 4. Algorithm performance heatmap
        pivot_table = rustworkx_data.pivot_table(
            index='algorithm',
            columns='dataset',
            values='time_seconds',
            aggfunc='mean'
        )

        if not pivot_table.empty:
            sns.heatmap(pivot_table, annot=True, fmt='.4f', cmap='YlOrRd_r',
                       cbar_kws={'label': 'Time (seconds)'}, linewidths=0.5, ax=ax4)
            ax4.set_title('Performance Heatmap')
            ax4.set_xlabel('Dataset')
            ax4.set_ylabel('Algorithm')
        else:
            ax4.text(0.5, 0.5, 'No data for heatmap', ha='center', va='center',
                     transform=ax4.transAxes, fontsize=12)
            ax4.set_title('Performance Heatmap')

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'rustworkx_performance.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def create_speedup_analysis(self):
        """Create speedup analysis (rustworkx vs NetworkX)"""
        if 'rustworkx' not in self.successful_df['library'].values or \
           'networkx' not in self.successful_df['library'].values:
            print("Cannot create speedup analysis - missing library data")
            return None

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('rustworkx vs NetworkX Speedup Analysis', fontsize=16, fontweight='bold')

        # Calculate speedups
        networkx_times = self.successful_df[self.successful_df['library'] == 'networkx']
        rustworkx_times = self.successful_df[self.successful_df['library'] == 'rustworkx']

        speedups = []
        for _, nx_row in networkx_times.iterrows():
            matching_rx = rustworkx_times[
                (rustworkx_times['algorithm'] == nx_row['algorithm']) &
                (rustworkx_times['dataset'] == nx_row['dataset'])
            ]
            if not matching_rx.empty:
                rx_row = matching_rx.iloc[0]
                speedup = nx_row['time_seconds'] / rx_row['time_seconds']
                speedups.append({
                    'algorithm': nx_row['algorithm'],
                    'dataset': nx_row['dataset'],
                    'speedup': speedup,
                    'networkx_time': nx_row['time_seconds'],
                    'rustworkx_time': rx_row['time_seconds'],
                    'nodes': nx_row['nodes']
                })

        if not speedups:
            print("No speedup data available")
            return None

        speedup_df = pd.DataFrame(speedups)

        # 1. Speedup by algorithm (top 10)
        algo_speedups = speedup_df.groupby('algorithm')['speedup'].mean().sort_values(ascending=False).head(10)
        bars = ax1.barh(range(len(algo_speedups)), algo_speedups.values, color='gold', alpha=0.8)
        ax1.set_yticks(range(len(algo_speedups)))
        ax1.set_yticklabels([name.replace('_', ' ').title() for name in algo_speedups.index], fontsize=9)
        ax1.set_xlabel('Speedup (x)')
        ax1.set_title('Top 10 Average Speedups by Algorithm')
        ax1.set_xscale('log')

        # Add speedup values
        for i, (bar, value) in enumerate(zip(bars, algo_speedups.values)):
            ax1.text(value + 0.1, bar.get_y() + bar.get_height()/2,
                    f'{value:.1f}x', va='center', fontweight='bold')

        # 2. Speedup distribution
        ax2.hist(speedup_df['speedup'], bins=15, color='lightcoral', alpha=0.8, edgecolor='black')
        ax2.set_xlabel('Speedup (x)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Speedup Distribution')
        ax2.set_xscale('log')
        ax2.grid(True, alpha=0.3)

        # Add statistics
        mean_speedup = speedup_df['speedup'].mean()
        median_speedup = speedup_df['speedup'].median()
        ax2.axvline(mean_speedup, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_speedup:.1f}x')
        ax2.axvline(median_speedup, color='blue', linestyle='--', linewidth=2, label=f'Median: {median_speedup:.1f}x')
        ax2.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'speedup_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()

        return speedup_df

    def generate_simple_report(self, speedup_df=None):
        """Generate simple text report"""
        report_path = "plots/benchmark_report.txt"

        with open(report_path, 'w') as f:
            f.write("=" * 50 + "\n")
            f.write("BENCHMARK ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")

            # Summary
            total_tests = len(self.df)
            successful_tests = len(self.successful_df)
            success_rate = successful_tests / total_tests

            f.write("SUMMARY\n")
            f.write("-" * 10 + "\n")
            f.write(f"Total tests: {total_tests}\n")
            f.write(f"Successful: {successful_tests}\n")
            f.write(f"Success rate: {success_rate:.1%}\n\n")

            # Library performance
            f.write("LIBRARY PERFORMANCE\n")
            f.write("-" * 20 + "\n")
            for library in self.df['library'].unique():
                lib_data = self.df[self.df['library'] == library]
                lib_success = lib_data['success'].mean()
                lib_avg_time = lib_data[lib_data['success']]['time_seconds'].mean() if lib_data['success'].any() else 0
                f.write(f"{library.upper()}:\n")
                f.write(f"  Success rate: {lib_success:.1%}\n")
                f.write(f"  Avg time: {lib_avg_time:.4f}s\n\n")

            # Algorithm performance
            f.write("ALGORITHM PERFORMANCE\n")
            f.write("-" * 25 + "\n")
            algo_stats = self.df.groupby('algorithm').agg({
                'success': 'mean',
                'time_seconds': 'mean'
            }).round(4)

            for algo in algo_stats.sort_values('success', ascending=False).index:
                row = algo_stats.loc[algo]
                f.write(f"{algo.replace('_', ' ').title():25s}: {row['success']:.1%} success, {row['time_seconds']:.4f}s avg\n")

            # Dataset info
            f.write("\nDATASETS\n")
            f.write("-" * 10 + "\n")
            dataset_info = self.df.groupby('dataset')[['nodes', 'edges']].first().sort_values('nodes')
            for dataset in dataset_info.index:
                info = dataset_info.loc[dataset]
                f.write(f"{dataset.title():15s}: {info['nodes']:6d} nodes, {info['edges']:8d} edges\n")

            # Speedup analysis
            if speedup_df is not None:
                f.write("\nSPEEDUP ANALYSIS\n")
                f.write("-" * 20 + "\n")
                f.write(f"Comparisons: {len(speedup_df)}\n")
                f.write(f"Average speedup: {speedup_df['speedup'].mean():.2f}x\n")
                f.write(f"Median speedup: {speedup_df['speedup'].median():.2f}x\n")
                f.write(f"Best speedup: {speedup_df['speedup'].max():.2f}x\n\n")

                f.write("Top 5 speedups:\n")
                top_speedups = speedup_df.nlargest(5, 'speedup')
                for i, (_, row) in enumerate(top_speedups.iterrows(), 1):
                    f.write(f"  {i}. {row['algorithm'].replace('_', ' ').title()} on {row['dataset'].title()}: "
                           f"{row['speedup']:.1f}x\n")

            # Recommendations
            f.write("\nRECOMMENDATIONS\n")
            f.write("-" * 15 + "\n")
            best_algorithms = algo_stats[algo_stats['success'] == 1.0]
            if not best_algorithms.empty:
                f.write(f"Most reliable algorithms: {', '.join(best_algorithms.index[:3])}\n")

            if speedup_df is not None:
                avg_speedup = speedup_df['speedup'].mean()
                if avg_speedup > 10:
                    f.write(f"rustworkx shows excellent performance ({avg_speedup:.1f}x speedup)\n")
                    f.write("Highly recommended for production use\n")
                elif avg_speedup > 2:
                    f.write(f"rustworkx shows good performance ({avg_speedup:.1f}x speedup)\n")
                    f.write("Recommended for performance-critical applications\n")

        print(f"Report saved to {report_path}")

    def create_all_visualizations(self):
        """Create all visualizations"""
        print("Creating benchmark visualizations...")

        self.create_summary_plots()
        print("✓ Summary plots created")

        self.create_rustworkx_performance_plot()
        print("✓ rustworkx performance analysis created")

        speedup_df = self.create_speedup_analysis()
        print("✓ Speedup analysis created")

        self.generate_simple_report(speedup_df)
        print("✓ Report generated")

        print(f"\n🎉 All visualizations saved to {self.output_dir}/")
        print("Files created:")
        for file in sorted(os.listdir(self.output_dir)):
            print(f"  - {file}")

def main():
    """Main execution"""
    print("📊 Creating benchmark visualizations...")

    try:
        visualizer = SimpleBenchmarkVisualizer()
        visualizer.create_all_visualizations()
    except FileNotFoundError:
        print("❌ Results file not found. Please run production_benchmark.py first.")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()