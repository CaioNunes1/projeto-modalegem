import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Carregar os dados
try:
    df = pd.read_csv('coffee_shop_revenue.csv')
except FileNotFoundError:
    print("Erro: O arquivo 'coffee_shop_revenue.csv' não foi encontrado na pasta.")
    exit()

# --- MODELAGEM DOS ESTADOS ---
q33 = df['Daily_Revenue'].quantile(0.33)
q66 = df['Daily_Revenue'].quantile(0.66)

def definir_estado(revenue):
    if revenue < q33: return 'Baixo'
    elif revenue < q66: return 'Médio'
    else: return 'Alto'

df['Estado_Atual'] = df['Daily_Revenue'].apply(definir_estado)
df['Estado_Seguinte'] = df['Estado_Atual'].shift(-1)
df_clean = df.dropna(subset=['Estado_Seguinte'])

# --- CADEIA DE MARKOV ---
matriz_transicao = pd.crosstab(df_clean['Estado_Atual'], 
                               df_clean['Estado_Seguinte'], 
                               normalize='index')
ordem = ['Baixo', 'Médio', 'Alto']
matriz_transicao = matriz_transicao.reindex(index=ordem, columns=ordem)

print("--- Matriz de Transição ---")
print(matriz_transicao)

# --- SIMULAÇÃO DE MONTE CARLO ---
def simular_mes(dias=30, estado_inicial='Médio'):
    estado_atual = estado_inicial
    # Médias de faturamento por estado
    medias = df.groupby('Estado_Atual')['Daily_Revenue'].mean()
    valores_map = {'Baixo': medias['Baixo'], 'Médio': medias['Médio'], 'Alto': medias['Alto']}
    
    faturamento_acumulado = valores_map[estado_inicial]
    contagem_baixo = 0
    
    for _ in range(dias - 1):
        probs = matriz_transicao.loc[estado_atual].values
        # Normalizar para evitar erro de arredondamento
        probs = probs / probs.sum()
        
        proximo_estado = np.random.choice(ordem, p=probs)
        
        faturamento_acumulado += valores_map[proximo_estado]
        if proximo_estado == 'Baixo':
            contagem_baixo += 1
        estado_atual = proximo_estado
        
    return faturamento_acumulado, contagem_baixo

# Rodar 1000 simulações
resultados_faturamento = []
contagem_dias_baixos = []

for _ in range(1000):
    fat, dias_ruins = simular_mes()
    resultados_faturamento.append(fat)
    contagem_dias_baixos.append(dias_ruins)

# --- GRÁFICOS (Versão Matplotlib Puro) ---
plt.figure(figsize=(12, 5))

# Gráfico 1
plt.subplot(1, 2, 1)
plt.hist(resultados_faturamento, bins=30, color='green', alpha=0.7, edgecolor='black')
plt.title('Previsão de Faturamento (30 dias)')
plt.xlabel('R$ Faturamento')
plt.ylabel('Frequência')
plt.axvline(np.mean(resultados_faturamento), color='red', linestyle='dashed', linewidth=1)

# Gráfico 2
plt.subplot(1, 2, 2)
# Contar frequência de dias ruins
from collections import Counter
counts = Counter(contagem_dias_baixos)
x = list(counts.keys())
y = list(counts.values())
plt.bar(x, y, color='salmon', edgecolor='black')
plt.title('Risco: Qtd de Dias Ruins no Mês')
plt.xlabel('Dias')
plt.ylabel('Ocorrências')

plt.tight_layout()
plt.show()

print(f"Média Esperada: R$ {np.mean(resultados_faturamento):,.2f}")