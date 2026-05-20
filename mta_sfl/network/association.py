import torch

def ofdma_association(iot_pos, puav_pos, B_total, Kmax, snr_th):
    d = torch.cdist(iot_pos, puav_pos) + 1e-3
    snr = 1.0 / (d ** 2 * 1e-9)
    N, M = snr.shape
    assign = torch.full((N,), -1, dtype=torch.long, device=iot_pos.device)
    load = torch.zeros(M, device=iot_pos.device)

    for i in torch.argsort(torch.max(snr, dim=1).values, descending=True):
        candidates = torch.argsort(snr[i], descending=True)
        for j in candidates:
            if snr[i, j] >= snr_th and load[j] < Kmax:
                assign[i] = j
                load[j] += 1
                break
    rates = torch.zeros(N, device=iot_pos.device)
    for i in range(N):
        j = assign[i]
        if j >= 0:
            Kj = torch.clamp(load[j], min=1.0)
            rates[i] = (B_total / Kj) * torch.log2(1.0 + snr[i, j])
    return assign, rates, snr, load
