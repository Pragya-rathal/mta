from pathlib import Path
import torch
from config import parse_args, seed_everything, dump_config
from datasets.dataset_loader import get_dataset
from simulation.environment import MTAEnvironment
from simulation.metrics import MetricsStore
from plots.generate_plots import generate_all_plots


def main():
    cfg, args = parse_args()
    seed_everything(cfg.seed)
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('GPU:', torch.cuda.get_device_name(0))

    train_loader, test_loader, in_ch, num_classes = get_dataset(cfg.dataset, cfg.data_dir, cfg.batch_size, cfg.num_workers)
    env = MTAEnvironment(cfg, train_loader, num_classes=num_classes, in_ch=in_ch)
    metrics = MetricsStore()

    for r in range(cfg.rounds):
        m = env.step(r)
        m['round'] = r
        metrics.add(**m)
        print(f"round={r} loss={m['loss']:.4f} acc={m['accuracy']:.4f} lat={m['latency']:.4f} en={m['total_energy']:.4f}")

    out_dir = Path(cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = out_dir / 'metrics.csv'
    metrics.save(metrics_csv)
    dump_config(cfg, out_dir / 'config.yaml')
    torch.save({'model': env.model.state_dict(), 'cfg': cfg.__dict__}, out_dir / 'checkpoint.pt')
    generate_all_plots(metrics_csv, out_dir)

if __name__ == '__main__':
    main()
