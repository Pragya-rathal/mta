def compute_energy(kappa, flops, freq, batch):
    return kappa * flops * batch * (freq ** 2)

def comm_energy(power, tx_time):
    return power * tx_time

def update_energy(residual, used):
    return max(0.0, residual - used)
