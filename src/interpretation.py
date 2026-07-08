

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Garante que a pasta exista
os.makedirs("results", exist_ok=True)

#cria dataframe com importância das variáveis do Random Forest
def feature_importance_rf(model, X):
    """
    Calcula a importância das variáveis utilizando Random Forest.
    Também salva um gráfico na pasta results.
    """

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })
# ordena variáveis da mais importante para a menos importante
    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

   # plota gráfico de barras com importância das variáveis
    plt.figure(figsize=(10,6))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature"
    )

    plt.title("Importância das Variáveis - Random Forest")

    plt.tight_layout()

    plt.savefig(
        "results/feature_importance.png",
        dpi=300
    )

    plt.show()
# retorna tabela de importancia 
    return importance

