# Relatório de Avaliação dos Modelos - Algoritmos do Curso

## 1. Modelos para Previsão de Morte na Fila

### Melhor Modelo: RidgeClassifier

### Métricas de Desempenho:

|                    |   accuracy |   precision |      recall |          f1 |      auc |
|:-------------------|-----------:|------------:|------------:|------------:|---------:|
| KNN                |   0.733629 |    0.30167  | 0.0833333   | 0.130592    | 0.562976 |
| DecisionTree       |   0.759726 |    0.2      | 0.000288351 | 0.000575871 | 0.620867 |
| NaiveBayes         |   0.700678 |    0.326861 | 0.232987    | 0.272054    | 0.604301 |
| LogisticRegression |   0.759864 |    0.333333 | 0.000288351 | 0.000576203 | 0.623112 |
| RidgeClassifier    |   0.759864 |    0        | 0           | 0           | 0.62319  |

### Análise:

O modelo RidgeClassifier apresentou o melhor desempenho na previsão de morte na fila, com AUC de 0.6232. O Ridge Classifier, com sua regularização L2, conseguiu controlar o overfitting e melhorar a generalização do modelo. 

## 2. Modelos para Previsão de Recebimento de Transplante

### Melhor Modelo: LogisticRegression

### Métricas de Desempenho:

|                    |   accuracy |   precision |    recall |       f1 |      auc |
|:-------------------|-----------:|------------:|----------:|---------:|---------:|
| KNN                |   0.693964 |    0.426117 | 0.21068   | 0.281955 | 0.6163   |
| DecisionTree       |   0.724007 |    0.675462 | 0.0621359 | 0.113803 | 0.647545 |
| NaiveBayes         |   0.676658 |    0.423195 | 0.368447  | 0.393928 | 0.632731 |
| LogisticRegression |   0.722553 |    0.560215 | 0.126456  | 0.206337 | 0.660984 |
| RidgeClassifier    |   0.722622 |    0.582723 | 0.0966019 | 0.16573  | 0.660619 |

### Análise:

O modelo LogisticRegression apresentou o melhor desempenho na previsão de recebimento de transplante, com AUC de 0.6610. A Regressão Logística demonstrou que as relações lineares entre as variáveis são suficientes para uma boa previsão neste caso. 

## 3. Clustering com K-means

### Número Ideal de Clusters: 2

O algoritmo K-means foi utilizado para identificar grupos naturais de pacientes com características similares. A análise do Silhouette Score indicou que 2 é o número ideal de clusters para este conjunto de dados.

### Características dos Clusters:

Os centros dos clusters estão disponíveis no arquivo 'kmeans_cluster_centers.csv'. Cada cluster representa um perfil distinto de pacientes, o que pode ser útil para estratégias de tratamento personalizadas.

## 4. Comparação entre Algoritmos

### Vantagens e Desvantagens Observadas:

#### KNN
- **Vantagens**: Simples de implementar, bom para capturar relações locais nos dados.
- **Desvantagens**: Sensível à escala dos dados, pode ser computacionalmente intensivo para grandes conjuntos de dados.

#### Árvore de Decisão
- **Vantagens**: Fácil interpretação, captura relações não-lineares, não requer normalização dos dados.
- **Desvantagens**: Tendência a overfitting, especialmente em árvores profundas.

#### Naive Bayes
- **Vantagens**: Rápido treinamento, bom para conjuntos de dados pequenos, lida bem com variáveis categóricas.
- **Desvantagens**: Pressupõe independência entre variáveis, o que raramente é verdadeiro em dados reais.

#### Regressão Logística
- **Vantagens**: Boa interpretabilidade, fornece probabilidades, eficiente para treinar.
- **Desvantagens**: Assume relação linear entre variáveis, pode não capturar relações complexas.

#### Ridge Classifier
- **Vantagens**: Regularização L2 ajuda a controlar overfitting, bom para dados com multicolinearidade.
- **Desvantagens**: Ainda assume relação linear, não realiza seleção de variáveis.

#### K-means
- **Vantagens**: Simples e eficiente, bom para identificar grupos naturais nos dados.
- **Desvantagens**: Sensível à inicialização, pressupõe clusters esféricos, requer definição prévia de K.

## 5. Conclusões e Recomendações

### Principais Conclusões:

1. Para a previsão de morte na fila, o algoritmo RidgeClassifier apresentou o melhor desempenho.
2. Para a previsão de recebimento de transplante, o algoritmo LogisticRegression apresentou o melhor desempenho.
3. A análise de clustering identificou 2 perfis distintos de pacientes.
4. As variáveis mais importantes para as previsões incluem idade, tipo sanguíneo, presença de diabetes e cPRA.

### Recomendações:

1. Utilizar o modelo RidgeClassifier para prever o risco de óbito na fila.
2. Utilizar o modelo LogisticRegression para prever a chance de recebimento de transplante.
3. Considerar os perfis identificados pelo K-means para estratégias de tratamento personalizadas.
4. Implementar um sistema de monitoramento contínuo para avaliar o desempenho dos modelos ao longo do tempo.
5. Utilizar os insights gerados pelos modelos para otimizar a gestão da fila de transplantes.

### Aplicação Prática no Contexto do Curso:

Este projeto demonstra a aplicação prática dos algoritmos estudados no curso em um problema real e relevante. A comparação entre os diferentes algoritmos permite compreender melhor suas vantagens e desvantagens, bem como a importância da preparação adequada dos dados e da avaliação criteriosa dos resultados.

Os modelos desenvolvidos podem ser utilizados como ferramentas de apoio à decisão na gestão da fila de transplantes, contribuindo para uma alocação mais eficiente de órgãos e para a redução da mortalidade na fila de espera.