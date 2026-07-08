# 🍷 Tech Challenge - Classificação da Qualidade de Vinhos com Machine Learning

## Objetivo

Este projeto foi desenvolvido como parte do **Tech Challenge** da disciplina de Machine Learning.

O objetivo é desenvolver modelos de classificação capazes de prever se um vinho é de **alta qualidade** ou **baixa/média qualidade**, utilizando apenas suas características físico-químicas.

Para simplificar o problema, a variável **quality** foi transformada em uma variável binária:

- **Alta Qualidade:** nota ≥ 7
- **Baixa/Média Qualidade:** nota < 7

---

# Base de Dados

Foi utilizada a base pública **Wine Quality Dataset (WineQT)**.

O conjunto de dados contém informações físico-químicas dos vinhos, como:

- Acidez fixa
- Acidez volátil
- Ácido cítrico
- Açúcar residual
- Cloretos
- Dióxido de enxofre livre
- Dióxido de enxofre total
- Densidade
- pH
- Sulfatos
- Teor alcoólico
- Qualidade do vinho

---

# Estrutura do Projeto

```
wine-quality-classification/
│
├── data/
│   └── WineQT.csv
│
├── notebook/
│   └── main.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── eda.py
│   ├── models.py
│   ├── evaluation.py
│   └── interpretation.py
│
├── results/
│
├── requirements.txt
│
└── README.md
```

---

# Etapas do Projeto

## 1. Compreensão do Problema

Inicialmente foi realizada a análise do problema proposto.

A variável **quality** foi transformada em uma variável binária denominada **quality_label**, representando:

- 0 → Baixa/Média Qualidade
- 1 → Alta Qualidade

---

## 2. Análise Exploratória dos Dados (EDA)

Foram realizadas análises para compreender o comportamento dos dados:

- Distribuição das variáveis
- Boxplots para identificação de outliers
- Heatmap de correlação
- Boxplots por classe
- Visualização utilizando PCA
- Análise do balanceamento das classes

Essa etapa permitiu identificar padrões, relações entre variáveis e possíveis fatores que influenciam a qualidade do vinho.

---

## 3. Pré-processamento dos Dados

As seguintes etapas foram realizadas:

- Remoção da coluna de identificação (Id)
- Criação da variável alvo binária
- Separação entre treino e teste
- Padronização das variáveis numéricas (StandardScaler)
- Análise de multicolinearidade utilizando VIF (Variance Inflation Factor)

---

## 4. Modelos de Machine Learning

Foram treinados e comparados quatro modelos supervisionados:

### Regressão Logística

Modelo linear utilizado como baseline para classificação binária.

### Support Vector Machine (SVM)

Modelo capaz de encontrar fronteiras de decisão não lineares através do Kernel RBF.

### Random Forest

Modelo baseado em árvores de decisão, utilizado também para identificar a importância das variáveis.

### K-Nearest Neighbors (KNN)

Modelo baseado na proximidade entre as observações.

---

# Avaliação dos Modelos

Os modelos foram avaliados utilizando as seguintes métricas:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Matriz de Confusão



Ao final, foi realizada uma comparação entre todos os modelos para identificar aquele com melhor desempenho.

| Modelo              | Accuracy | Precision | Recall  | F1-Score | ROC-AUC |
|---------------------|----------|-----------|---------|----------|---------|
| Random Forest       | 0.9127   | 0.75      | 0.5625  | 0.6429   | 0.8918  |
| KNN                 | 0.8952   | 0.6429    | 0.5625  | 0.60     | 0.8690  |
| SVM RBF             | 0.8996   | 0.7647    | 0.4063  | 0.5306   | 0.8498  |
| Logistic Regression | 0.7991   | 0.3793    | 0.6875  | 0.4889   | 0.8504  |


---

# Interpretação dos Resultados

Após o treinamento do Random Forest, foi realizada uma análise da importância das variáveis.

Essa etapa permite identificar quais características físico-químicas possuem maior influência na classificação da qualidade dos vinhos.

Essas informações podem auxiliar produtores na tomada de decisão durante o processo produtivo, permitindo um maior controle dos fatores que impactam diretamente a qualidade final do produto.


---

# Tecnologias Utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Statsmodels

---

# Como Executar

Clone o repositório:

```bash
git clone <url-do-repositorio>
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

Abra o notebook:

```
notebook/main.ipynb
```

Execute todas as células para reproduzir toda a análise.

---

# Principais Resultados

O projeto permitiu comparar diferentes algoritmos de Machine Learning para classificação da qualidade dos vinhos.

A análise exploratória evidenciou relações importantes entre algumas características físico-químicas e a variável alvo.

Ao final, foi possível identificar o modelo com melhor desempenho utilizando métricas de classificação e interpretar quais variáveis possuem maior influência sobre a qualidade do vinho.

---

# Melhorias Futuras

Como continuidade do projeto, podem ser implementadas melhorias como:

- Otimização de hiperparâmetros (GridSearchCV)
- Validação Cruzada (Cross Validation)
- Modelos XGBoost e LightGBM
- Explicabilidade utilizando SHAP
- Deploy do modelo utilizando Streamlit

---

# Autor

Projeto desenvolvido para o **Tech Challenge** da disciplina de Machine Learning.

# Repositório

<https://github.com/analivia1990/Fiap-Fase-2>
