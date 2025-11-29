import numpy as np
import pandas as pd

# se você tem o array `pts` no ambiente (resultado das simulações):
# pts = ...  # numpy array que seu script produziu

# ou carregue do CSV gerado
df = pd.read_csv("montecarlo_results_points.csv")
pts = df['n_points'].values

print("Média:", np.mean(pts))
print("Mediana:", np.median(pts))
print("Desvio padrão:", np.std(pts))
print("Quantis (5,25,50,75,95):", np.percentile(pts, [5,25,50,75,95]))
print("Proporção >200 pontos:", (pts > 200).mean())
print("Proporção >250 pontos:", (pts > 250).mean())
