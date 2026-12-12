# A02_01 — Previsão de cancelamento de clientes

Nesta atividade, desenvolvemos uma aplicação em Python para estimar a probabilidade de um cliente cancelar o serviço (*churn*). A interface em Streamlit permite analisar um cliente por vez ou enviar uma lista em CSV e baixar os resultados.

## Como o modelo foi treinado

Usamos o histórico de `churn_data.csv` para relacionar o cancelamento, registrado na coluna `cancelou`, a cinco características do cliente. O script separa 80% dos registros para treino e 20% para teste, mantendo a proporção de cancelamentos nos dois grupos.

Em seguida, o script padroniza os dados com `StandardScaler`, treina um classificador Random Forest com 300 árvores e calcula as previsões para o conjunto de teste. O modelo treinado fica salvo em `modelo_churn_v1.pkl`.

## Como executar

Na pasta do projeto, com o ambiente Python ativo, execute os comandos na ordem abaixo. O segundo comando gera o modelo necessário para abrir a interface.

```powershell
python -m pip install -r requirements.txt
python model-creator.py
python -m streamlit run interface.py
```

## Como testar com vários clientes

Na interface, escolha a análise em lote e envie `clientes_500_realistas.csv`. Para usar outra base, mantenha as cinco colunas do exemplo.

| Coluna | Informação |
| --- | --- |
| `tempo_contrato` | Duração do contrato |
| `valor_mensal` | Mensalidade |
| `reclamacoes` | Quantidade de reclamações |
| `nota_satisfacao` | Nota de satisfação |
| `chamados_suporte` | Quantidade de chamados de suporte |

Após a análise, use **Baixar análise em CSV** para salvar os resultados em `analise_churn.csv`.
