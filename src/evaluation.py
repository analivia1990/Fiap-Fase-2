
# importa as bibliotecas 
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Garante que a pasta exista
os.makedirs("results", exist_ok=True)

#calcula métricas principais do modelo
def evaluate_model(model_name, y_test, y_pred, y_prob=None):
   

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred)
    }
# calcula ROC-AUC se houver probabilidade
    if y_prob is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_test, y_prob)

    # matriz de confusão
    cm = confusion_matrix(y_test, y_pred)


    plt.figure(figsize=(5,4))
# plota a matriz de confusao
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False
    )

    plt.title(f"Matriz de Confusão - {model_name}")
    plt.xlabel("Predito")
    plt.ylabel("Real")

# criando o nome dos arquivos 
    filename = (
        model_name
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    plt.tight_layout()
# salvando 
    plt.savefig(
        f"results/{filename}_confusion_matrix.png",
        dpi=300
    )

    plt.show()
# retorno de metricas
    return metrics

# metricas em dataframe
def compare_models(results_dict):
  

    df = pd.DataFrame(results_dict).T
# ordena os modelos
    df = df.sort_values(
        by="F1-Score",
        ascending=False
    )

   # salvando as metricas em CSV
    df.to_csv(
        "results/model_metrics.csv",
        index=True
    )

    # plota grafico comparando F1 score dos modelos
    plt.figure(figsize=(10,6))

    df["F1-Score"].plot(
        kind="bar",
        rot=0
    )

    plt.title("Comparação entre os Modelos")
    plt.ylabel("F1-Score")

    plt.tight_layout()

    plt.savefig(
        "results/model_comparison.png",
        dpi=300
    )

    plt.show()
# retorno df com metricas
    return df