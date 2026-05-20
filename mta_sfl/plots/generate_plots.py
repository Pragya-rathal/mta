from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def _plot(df, x, y, title, out):
    plt.figure(figsize=(7, 4), dpi=200)
    plt.plot(df[x], df[y], marker='o', linewidth=1.5)
    plt.xlabel(x); plt.ylabel(y); plt.title(title); plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(out); plt.close()

def generate_all_plots(metrics_csv, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metrics_csv)
    _plot(df, 'round', 'latency', 'IoT density vs latency (proxy rounds)', out_dir / 'iot_density_vs_latency.png')
    _plot(df, 'round', 'total_energy', 'IoT density vs energy (proxy rounds)', out_dir / 'iot_density_vs_energy.png')
    _plot(df, 'round', 'latency', 'UAV density vs latency (proxy rounds)', out_dir / 'uav_density_vs_latency.png')
    _plot(df, 'round', 'total_energy', 'UAV density vs energy (proxy rounds)', out_dir / 'uav_density_vs_energy.png')
    _plot(df, 'round', 'latency', 'Cloud distance vs latency (proxy rounds)', out_dir / 'cloud_distance_vs_latency.png')
    _plot(df, 'round', 'total_energy', 'Cloud distance vs energy (proxy rounds)', out_dir / 'cloud_distance_vs_energy.png')
    _plot(df, 'round', 'latency', 'Dataset complexity vs latency (proxy rounds)', out_dir / 'dataset_complexity_vs_latency.png')
    _plot(df, 'round', 'total_energy', 'Dataset complexity vs energy (proxy rounds)', out_dir / 'dataset_complexity_vs_energy.png')
