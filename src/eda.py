# Importando as bibliotecas
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Garante que a pasta results exista
os.makedirs("results", exist_ok=True)

# Plota o balanceamento das classes  e salva o grafico
def plot_class_balance(wine):
    plt.figure(figsize=(6,4))
    sns.countplot(x="quality_label", data=wine)
    plt.title("Balanceamento das Classes")
    plt.xlabel("Classe")
    plt.ylabel("Quantidade")
    plt.tight_layout()

    plt.savefig("results/class_balance.png", dpi=300)
    plt.show()

# Plota histogramas das variáveis físico-químicas e salva o grafico 
def plot_distributions(wine):
    wine.hist(figsize=(14,12))

    plt.suptitle("Distribuição das Variáveis")
    plt.tight_layout()

    plt.savefig("results/distributions.png", dpi=300)
    plt.show()

# Plota boxplots para identificar outliers e salva o grafico 
def plot_boxplots(wine):

    plt.figure(figsize=(15,8))

    sns.boxplot(
        data=wine.drop(columns=["quality", "quality_label"])
    )

    plt.xticks(rotation=45)
    plt.title("Detecção de Outliers")
    plt.tight_layout()

    plt.savefig("results/boxplots.png", dpi=300)
    plt.show()

# Calcula matriz de correlação entre variaveis
def plot_correlation(wine):

    corr = wine.select_dtypes(include="number").corr()

    plt.figure(figsize=(12,10))
#Plota heatmap da correlação e salva o grafico 
    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Matriz de Correlação")
    plt.tight_layout()

    plt.savefig("results/correlation_heatmap.png", dpi=300)
    plt.show()

# lista de variaveis sem a qualidade

def plot_boxplots_by_class(wine):

    features = wine.columns.drop(["quality", "quality_label"])

    plt.figure(figsize=(15,22))
# Plota boxplots comparando cada variável por classe e salva o grafico 
    for i, col in enumerate(features, 1):

        plt.subplot(6, 2, i)

        sns.boxplot(
            x="quality_label",
            y=col,
            data=wine
        )

        plt.title(col)

    plt.tight_layout()

    plt.savefig("results/boxplots_by_class.png", dpi=300)
    plt.show()

# seleciona variaveis sem qualidade, padroniza os dados, salva grafico
def plot_pca(wine):

    features = wine.columns.drop(["quality", "quality_label"])

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(wine[features])

    pca = PCA(n_components=2)

    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(8,6))
# plota os pontos coloridos para a classe 
    scatter = plt.scatter(
        X_pca[:,0],
        X_pca[:,1],
        c=wine["quality_label"],
        cmap="coolwarm",
        alpha=0.8
    )

    plt.title("PCA - Visualização das Classes")

    plt.xlabel("Componente Principal 1")
    plt.ylabel("Componente Principal 2")

    plt.colorbar(scatter, label="Classe")

    plt.tight_layout()

    plt.savefig("results/pca.png", dpi=300)

    plt.show()
