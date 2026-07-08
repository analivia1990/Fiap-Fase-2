#importando as bibliotecas 

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

# lendo csv
def load_data(path):
    wine = pd.read_csv(path)
# remove coluna id se houver 
    if "Id" in wine.columns:
        wine = wine.drop(columns=["Id"])
# cria variável binária de qualidade (1 = alta qualidade)
    wine["quality_label"] = (wine["quality"] >= 7).astype(int)

    return wine

 # separa variáveis independentes e separa variavel alvo 
def split_scale(wine):
    X = wine.drop(columns=["quality", "quality_label"])
    y = wine["quality_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
# cria objeto de padronização
    scaler = StandardScaler()
# padroniza dados do treino e teste
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X": X,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "scaler": scaler
    }

# cria DF para VIF Inflação de variancia
def calculate_vif(X):
    vif = pd.DataFrame()
    vif["feature"] = X.columns
    vif["VIF"] = [
        variance_inflation_factor(X.values, i)
        for i in range(X.shape[1])
    ]
# ordena da maior multicolinearidade para a menor
    return vif.sort_values(by="VIF", ascending=False)