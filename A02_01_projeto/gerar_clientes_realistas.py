import numpy as np
import pandas as pd

rng = np.random.default_rng(2028)
n = 500

# Tempo de contrato: mais clientes novos do que antigos (comum em bases reais)
tempo = np.clip(np.round(rng.exponential(22, n)) + 1, 1, 60).astype(int)

# Valor mensal: clientes antigos tendem a ter planos maiores (fizeram upgrade)
valor = np.clip(45 + 0.9 * tempo + rng.normal(0, 25, n), 20, 150).round(2)

# "Insatisfação" escondida de cada cliente: maior em clientes novos e em planos caros
insatisfacao = rng.normal(0, 1, n) - 0.015 * (tempo - 30) + 0.006 * (valor - 85)

# Chamados de suporte: clientes insatisfeitos abrem mais chamados
chamados = np.clip(rng.poisson(np.exp(0.45 + 0.45 * insatisfacao)), 0, 10)

# Reclamações: crescem com a insatisfação e com os chamados (problema não resolvido)
reclamacoes = np.clip(rng.poisson(np.exp(-0.4 + 0.55 * insatisfacao + 0.12 * chamados)), 0, 10)

# Nota de satisfação: cai com a insatisfação e com as reclamações
nota = np.clip(np.round(3.6 - 0.8 * insatisfacao - 0.25 * reclamacoes
                        + rng.normal(0, 0.5, n)), 1, 5).astype(int)

df = pd.DataFrame({
    "tempo_contrato": tempo,
    "valor_mensal": valor,
    "reclamacoes": reclamacoes,
    "nota_satisfacao": nota,
    "chamados_suporte": chamados,
})
df.to_csv("clientes_500_realistas.csv", index=False)

print(df.describe().round(1).loc[["min", "mean", "max"]].to_string())
print()
print(df.corr().round(2).to_string())
