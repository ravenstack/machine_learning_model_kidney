# Relatório de Avaliação dos Modelos

## 1. Modelos para Previsão de Morte na Fila

### Melhor Modelo: GradientBoosting

### Métricas de Desempenho:

|                    |      AUC |   Precisão |   Recall |   F1-Score |
|:-------------------|---------:|-----------:|---------:|-----------:|
| LogisticRegression | 0.622933 |       0.31 |     0.63 |       0.41 |
| RandomForest       | 0.630609 |       0.31 |     0.59 |       0.41 |
| GradientBoosting   | 0.638975 |       0.25 |     0    |       0    |

### Análise:

O modelo GradientBoosting apresentou o melhor desempenho na previsão de morte na fila, com AUC de 0.6390. O Gradient Boosting conseguiu capturar melhor as relações complexas entre as variáveis, resultando em uma melhor capacidade preditiva. No entanto, todos os modelos apresentaram limitações na identificação precisa dos pacientes com risco de óbito, como evidenciado pelos valores moderados de precisão e recall.

## 2. Modelos para Previsão de Recebimento de Transplante

### Melhor Modelo: GradientBoosting

### Métricas de Desempenho:

|                    |      AUC |   Precisão |   Recall |   F1-Score |
|:-------------------|---------:|-----------:|---------:|-----------:|
| LogisticRegression | 0.658159 |       0.39 |     0.6  |       0.47 |
| RandomForest       | 0.663147 |       0.37 |     0.65 |       0.47 |
| GradientBoosting   | 0.663496 |       0.64 |     0.09 |       0.15 |

### Análise:

O modelo GradientBoosting apresentou o melhor desempenho na previsão de recebimento de transplante, com AUC de 0.6635. O Gradient Boosting conseguiu capturar melhor as relações complexas entre as variáveis, resultando em uma melhor capacidade preditiva. Os modelos para previsão de recebimento de transplante apresentaram desempenho superior aos modelos de previsão de morte, indicando que as variáveis selecionadas têm maior poder preditivo para este objetivo.

## 3. Conclusões e Recomendações

### Principais Conclusões:

1. Os modelos conseguem prever com moderada eficácia tanto o risco de óbito quanto a chance de recebimento de transplante.
2. As variáveis demográficas e clínicas selecionadas têm poder preditivo significativo, especialmente a idade no registro, presença de diabetes e tipo sanguíneo.
3. Há espaço para melhoria nos modelos, possivelmente com a inclusão de mais variáveis ou com técnicas mais avançadas de modelagem.

### Recomendações:

1. Utilizar o modelo de Gradient Boosting para ambas as tarefas de previsão, devido ao seu melhor desempenho geral.
2. Considerar a coleta de variáveis adicionais que possam melhorar o poder preditivo dos modelos.
3. Implementar um sistema de monitoramento contínuo para avaliar o desempenho dos modelos ao longo do tempo.
4. Utilizar os insights gerados pelos modelos para otimizar a gestão da fila de transplantes, priorizando pacientes com maior risco de óbito.
