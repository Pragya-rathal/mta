def route_reward(clustering, hops, energy_ratio, w1=1.0, w2=1.0, w3=1.0):
    return w1 * clustering - w2 * hops - w3 * energy_ratio
