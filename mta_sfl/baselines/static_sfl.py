from simulation.environment import MTAEnvironment

def run_baseline(cfg, train_loader, num_classes, in_ch):
    env = MTAEnvironment(cfg, train_loader, num_classes=num_classes, in_ch=in_ch)
    return env
