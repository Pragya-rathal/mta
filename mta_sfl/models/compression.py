import torch

def topk_encode(x: torch.Tensor, ratio: float):
    flat = x.flatten()
    n = flat.numel()
    k = max(1, int(n * ratio))
    _, idx = torch.topk(flat.abs(), k, sorted=False)
    vals = flat[idx]
    payload_bits = k * (x.element_size() * 8 + 32)
    full_bits = n * x.element_size() * 8
    cr = full_bits / max(payload_bits, 1)
    return {"idx": idx, "vals": vals, "shape": x.shape, "payload_bits": payload_bits, "cr": cr, "k": k}

def topk_decode(packet, device):
    out = torch.zeros(int(torch.tensor(packet["shape"]).prod().item()), device=device, dtype=packet["vals"].dtype)
    out[packet["idx"]] = packet["vals"]
    return out.view(packet["shape"])

def compression_error(reference, reconstructed):
    return torch.norm(reference - reconstructed) / (torch.norm(reference) + 1e-12)
