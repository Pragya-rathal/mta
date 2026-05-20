import torch
import networkx as nx

def snr_matrix(positions, tx_power=1.0, noise=1e-9):
    d = torch.cdist(positions, positions) + 1e-3
    snr = tx_power / (d ** 2 * noise)
    snr.fill_diagonal_(0)
    return snr

def build_graph(positions, gamma, tx_power=1.0, noise=1e-9):
    snr = snr_matrix(positions, tx_power, noise)
    n = positions.shape[0]
    G = nx.Graph(); G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if snr[i, j].item() >= gamma:
                G.add_edge(i, j, snr=float(snr[i, j].item()), weight=1.0 / (snr[i, j].item() + 1e-12))
    return G, snr

def graph_features(G, cloud_idx):
    cl = nx.clustering(G)
    hops = {}
    for n in G.nodes:
        hops[n] = nx.shortest_path_length(G, n, cloud_idx) if nx.has_path(G, n, cloud_idx) else 999
    return cl, hops
