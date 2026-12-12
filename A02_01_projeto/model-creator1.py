
#ETAPA 1: IMPORTAR MODULOS NECESSARIOS
import pandas as pd #FERRAMENTA PARA TRABALHAR COM PLANILHAS DE DADOS
import joblib #FERRAMENTA PARA SALVAR E CARREGAR MODELOS DE MACHINE LEARNING

#libs do scikit-learn (toolset de IA E MACHINE LEARNING)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


#ETAPA 2: LER ARQUIVO CSV COM OS DADOS DE TREINAMENTO
try:
    print("Carregando arquivo 'churn_data.csv'...")
    df = pd.read_csv('churn_data.csv')
    print(f"Sucesso. {len(df)} linhas importadas.")
except FileNotFoundError:
    print("Erro: Arquivo nao encontrado. Verifique se o arquivo 'churn_data.csv' está no diretório correto.")
    exit()


#ETAPA 3: PRÉ-PROCESSAMENTO DOS DADOS
#3.1 separar perguntas (x) e respostas (y)
X = df.drop('cancelou', axis=1)
y = df['cancelou']

#3.2 dividindo treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
    )


#ETAPA 4: TREINAMENTO DO MODELO E PREVISAO DE DADOS
modelo_churn = Pipeline([
    ('padronizador', StandardScaler()),  # Padroniza os dados
    ('classificador', RandomForestClassifier(
        n_estimators=300,
        min_samples_split=3,
        random_state=42,
        n_jobs=-1
    ))
])

#4.2 COMANDO FIT (treinar / ajustar) o modelo com os dados de treino
modelo_churn.fit(X_train, y_train)

#4.3 COMANDO PREDICT (prever) os dados de teste
previsoes = modelo_churn.predict(X_test)
probabilidades = modelo_churn.predict_proba(X_test)[:, 1]  # Probabilidade de churn (classe positiva)


#ETAPA 5: DEPLOY (SALVANDO O TRABALHO)
joblib.dump(modelo_churn, 'modelo_churn_v1.pkl')
print("Modelo salvo como 'modelo_churn_v1.pkl' com sucesso.")
