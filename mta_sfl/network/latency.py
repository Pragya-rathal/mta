def stage_compute_latency(flops, freq, batch):
    return (flops * batch) / (freq + 1e-12)

def stage_comm_latency(bits, rate):
    return bits / (rate + 1e-12)

def total_latency(*parts):
    return sum(parts)
