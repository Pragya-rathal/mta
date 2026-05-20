import pandas as pd

class MetricsStore:
    def __init__(self): self.rows = []
    def add(self, **kwargs): self.rows.append(kwargs)
    def save(self, path): pd.DataFrame(self.rows).to_csv(path, index=False)
