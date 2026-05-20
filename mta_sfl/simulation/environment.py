import torch
from torch.cuda.amp import autocast, GradScaler
from models.cnn import SplitCNN
from models.split_model import MultiTierSplitModel
from models.compression import topk_encode, topk_decode, compression_error
from agents.ddqn_agent import DDQNAgent
from agents.linucb_agent import LinUCB
from network.association import ofdma_association
from network.topology import build_graph, graph_features
from network.routing import route_reward
from network.latency import stage_compute_latency, stage_comm_latency, total_latency
from network.energy import compute_energy, comm_energy, update_energy

class MTAEnvironment:
    def __init__(self, cfg, train_loader, num_classes, in_ch):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.loader = train_loader
        self.model = SplitCNN(in_ch, num_classes).to(self.device)
        if torch.cuda.device_count() > 1:
            self.model = torch.nn.DataParallel(self.model)
        self.split_model = MultiTierSplitModel(self.model.module if hasattr(self.model, 'module') else self.model, self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.scaler = GradScaler(enabled=(self.device.type == 'cuda'))

        self.iot_pos = torch.rand(cfg.num_iot, 2, device=self.device) * 1000
        self.puav_pos = torch.rand(cfg.num_primary, 2, device=self.device) * 1000
        self.ruav_pos = torch.rand(cfg.num_relay, 2, device=self.device) * 1000
        self.cloud_pos = torch.tensor([[500.0, 500.0]], device=self.device)
        self.iot_e = torch.full((cfg.num_iot,), cfg.e_init_iot, device=self.device)
        self.puav_e = torch.full((cfg.num_primary,), cfg.e_init_uav, device=self.device)
        self.ruav_e = torch.full((cfg.num_relay,), cfg.e_init_uav, device=self.device)

        self.state_dim = 4 + cfg.num_relay
        self.ddqn = [DDQNAgent(self.state_dim, cfg.num_relay, cfg, self.device) for _ in range(cfg.num_primary)]
        self.linucb = LinUCB(self.split_model.model.depth, 10, cfg.linucb_alpha, cfg.linucb_lambda, self.device)
        self.regret = 0.0

    def move(self):
        self.puav_pos = torch.clamp(self.puav_pos + torch.randn_like(self.puav_pos) * 10.0, 0, 1000)
        self.ruav_pos = torch.clamp(self.ruav_pos + torch.randn_like(self.ruav_pos) * 10.0, 0, 1000)

    def step(self, round_idx):
        self.move()
        assoc, rates, iot_puav_snr, load = ofdma_association(self.iot_pos, self.puav_pos, self.cfg.bandwidth, self.cfg.kmax, self.cfg.snr_min)

        full = torch.cat([self.cloud_pos, self.puav_pos, self.ruav_pos], dim=0)
        G, snr = build_graph(full, self.cfg.gamma_threshold)
        cl, hops = graph_features(G, cloud_idx=0)

        selected_relays, ddqn_reward_log = [], []
        for p in range(self.cfg.num_primary):
            relay_snr_vec = snr[1 + p, 1 + self.cfg.num_primary:]
            state = torch.cat([
                torch.tensor([cl.get(1 + p, 0.0), hops.get(1 + p, 999), self.puav_e[p] / self.cfg.e_init_uav, relay_snr_vec.mean()], device=self.device),
                relay_snr_vec
            ], dim=0).float()
            a = self.ddqn[p].act(state)
            ext = route_reward(cl.get(1 + p, 0.0), hops.get(1 + p, 999), float(1.0 - self.ruav_e[a] / self.cfg.e_init_uav), self.cfg.w1, self.cfg.w2, self.cfg.w3)
            intr = self.ddqn[p].intrinsic(state, a)
            total_r = ext + intr
            self.ddqn[p].rb.push(state, a, total_r, state, 0.0)
            selected_relays.append(a)
            ddqn_reward_log.append(total_r)

        contexts = []
        feasible = []
        e_feat = torch.tensor([self.iot_e.mean(), self.puav_e.mean(), self.ruav_e.mean()], device=self.device) / self.cfg.e_init_uav
        cpu_feat = torch.tensor([self.cfg.iot_cpu, self.cfg.puav_cpu, self.cfg.ruav_cpu], device=self.device) / self.cfg.cloud_cpu
        tx_feat = torch.tensor([rates[rates > 0].mean() if torch.any(rates > 0) else torch.tensor(1.0, device=self.device), snr.mean(), iot_puav_snr.mean(), load.mean()], device=self.device)
        for act in self.linucb.actions:
            x = torch.cat([e_feat, cpu_feat, tx_feat]).float()
            contexts.append(x)
            feasible.append(True)
        contexts = torch.stack(contexts)

        arm_idx, split, _ = self.linucb.select(contexts, feasible)
        bridge = bool(self.ruav_e[torch.tensor(selected_relays, device=self.device)].min() < self.cfg.e_critical)
        if bridge:
            split = (split[0], split[1], split[1])

        xb, yb = next(iter(self.loader))
        xb = xb.to(self.device, non_blocking=True)
        yb = yb.to(self.device, non_blocking=True)

        with autocast(enabled=(self.device.type == 'cuda')):
            out, acts = self.split_model.forward_split(xb, split, bridge=bridge)
            pkt1 = topk_encode(acts['iot_smash'], self.cfg.topk_ratio)
            pkt2 = topk_encode(acts['puav_smash'], self.cfg.topk_ratio)
            iot_smash_hat = topk_decode(pkt1, self.device)
            puav_smash_hat = topk_decode(pkt2, self.device)
            loss = torch.nn.functional.cross_entropy(out, yb)

        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt)
        self.scaler.update()

        for agent in self.ddqn:
            agent.update()

        err = (compression_error(acts['iot_smash'], iot_smash_hat) + compression_error(acts['puav_smash'], puav_smash_hat)) / 2
        flops_iot, flops_puav, flops_ruav, flops_cloud = 5e7, 8e7, (0.0 if bridge else 6e7), 9e7
        rate = rates[rates > 0].mean() if torch.any(rates > 0) else torch.tensor(1.0, device=self.device)

        t1 = stage_compute_latency(flops_iot, self.cfg.iot_cpu, self.cfg.batch_size) + stage_comm_latency(pkt1['payload_bits'], rate)
        t2 = stage_compute_latency(flops_puav, self.cfg.puav_cpu, self.cfg.batch_size) + stage_comm_latency(pkt2['payload_bits'], rate)
        t3 = stage_compute_latency(flops_ruav, self.cfg.ruav_cpu, self.cfg.batch_size) + stage_comm_latency(pkt2['payload_bits'], rate)
        t4 = stage_compute_latency(flops_cloud, self.cfg.cloud_cpu, self.cfg.batch_size)
        ttot = total_latency(t1, t2, t3, t4)

        e1 = compute_energy(self.cfg.kappa, flops_iot, self.cfg.iot_cpu, self.cfg.batch_size) + comm_energy(self.cfg.tx_power_iot, t1)
        e2 = compute_energy(self.cfg.kappa, flops_puav, self.cfg.puav_cpu, self.cfg.batch_size) + comm_energy(self.cfg.tx_power_uav, t2)
        e3 = compute_energy(self.cfg.kappa, flops_ruav, self.cfg.ruav_cpu, self.cfg.batch_size) + comm_energy(self.cfg.tx_power_uav, t3)
        et = e1 + e2 + e3

        self.regret += max(0.0, float(ttot / 100.0 + et / 1000.0))
        lin_reward = -float(ttot + et)
        self.linucb.update(arm_idx, contexts[arm_idx], torch.tensor(lin_reward, device=self.device))

        self.iot_e = torch.clamp(self.iot_e - e1 / self.cfg.num_iot, min=0)
        self.puav_e = torch.clamp(self.puav_e - e2 / self.cfg.num_primary, min=0)
        self.ruav_e = torch.clamp(self.ruav_e - e3 / self.cfg.num_relay, min=0)

        return {
            'accuracy': float((out.argmax(1) == yb).float().mean().item()),
            'latency': float(ttot), 'communication_energy': float(comm_energy(self.cfg.tx_power_iot, t1) + comm_energy(self.cfg.tx_power_uav, t2 + t3)),
            'computation_energy': float(compute_energy(self.cfg.kappa, flops_iot + flops_puav + flops_ruav, self.cfg.puav_cpu, self.cfg.batch_size)),
            'total_energy': float(et), 'regret': float(self.regret), 'routing_stability': float(torch.tensor(selected_relays, dtype=torch.float32).std().item()),
            'throughput': float(self.cfg.batch_size / max(float(ttot), 1e-9)), 'compression_ratio': float((pkt1['cr'] + pkt2['cr']) / 2),
            'ddqn_reward': float(sum(ddqn_reward_log) / len(ddqn_reward_log)), 'linucb_reward': float(lin_reward), 'loss': float(loss.item()), 'bridge': int(bridge),
            'split_p1': split[0], 'split_p2': split[1], 'split_p3': split[2], 'compression_error': float(err.item())
        }
