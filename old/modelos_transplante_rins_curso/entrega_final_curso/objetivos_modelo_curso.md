# Definição dos Objetivos do Modelo de Machine Learning para Transplante de Rins

## Objetivos Principais

Com base nos algoritmos estudados no curso e nas variáveis identificadas como mais relevantes, definimos os seguintes objetivos para o modelo de machine learning:

### 1. Prever o Risco de Óbito na Fila de Espera

**Tipo de Tarefa:** Classificação Binária  
**Variável Alvo:** `death_binary` (0 = Não, 1 = Sim)  
**Algoritmos a serem aplicados:**
- KNN (K-Nearest Neighbors)
- Árvore de Decisão
- Naive Bayes
- Regressão Logística
- Regressão com Regularização (Ridge/LASSO adaptados para classificação)

**Variáveis Preditoras:**
1. age_at_list_registration (Idade no registro)
2. diabetes (Presença de diabetes)
3. Blood_type (Tipo sanguíneo)
4. underline_disease (Doença de base)
5. prior_transplant (Transplante anterior)
6. sex (Sexo)
7. cPRA (Percentual de Reatividade contra Painel)
8. race (Raça/etnia)
9. number_transfusion (Número de transfusões)
10. time_on_Dialysis (Tempo em diálise)

**Métricas de Avaliação:**
- Acurácia: Proporção geral de previsões corretas
- Precisão: Proporção de verdadeiros positivos entre os casos previstos como positivos
- Recall (Sensibilidade): Proporção de verdadeiros positivos identificados corretamente
- F1-Score: Média harmônica entre precisão e recall
- AUC-ROC: Área sob a curva ROC, para avaliar a capacidade discriminativa do modelo
- Matriz de Confusão: Para visualização dos erros e acertos

### 2. Prever a Chance de Receber Transplante

**Tipo de Tarefa:** Classificação Binária  
**Variável Alvo:** `transplant_binary` (0 = Não, 1 = Sim)  
**Algoritmos a serem aplicados:**
- KNN (K-Nearest Neighbors)
- Árvore de Decisão
- Naive Bayes
- Regressão Logística
- Regressão com Regularização (Ridge/LASSO adaptados para classificação)

**Variáveis Preditoras:**
1. age_at_list_registration (Idade no registro)
2. cPRA (Percentual de Reatividade contra Painel)
3. Blood_type (Tipo sanguíneo)
4. prior_transplant (Transplante anterior)
5. diabetes (Presença de diabetes)
6. underline_disease (Doença de base)
7. number_prior_transplant (Número de transplantes anteriores)
8. sex (Sexo)
9. race (Raça/etnia)
10. time_on_Dialysis (Tempo em diálise)

**Métricas de Avaliação:**
- Acurácia: Proporção geral de previsões corretas
- Precisão: Proporção de verdadeiros positivos entre os casos previstos como positivos
- Recall (Sensibilidade): Proporção de verdadeiros positivos identificados corretamente
- F1-Score: Média harmônica entre precisão e recall
- AUC-ROC: Área sob a curva ROC, para avaliar a capacidade discriminativa do modelo
- Matriz de Confusão: Para visualização dos erros e acertos

### 3. Identificar Perfis de Pacientes Similares (Objetivo Complementar)

**Tipo de Tarefa:** Clustering (Agrupamento)  
**Algoritmo a ser aplicado:**
- K-means

**Variáveis para Agrupamento:**
- Todas as variáveis preditoras utilizadas nos modelos de classificação

**Métricas de Avaliação:**
- Silhouette Score: Para avaliar a qualidade dos clusters formados
- Inércia (Within-cluster sum of squares): Para determinar o número ideal de clusters
- Análise de características dos clusters: Para identificar perfis distintos de pacientes

## Abordagem Metodológica

Para cada algoritmo e objetivo, seguiremos a seguinte metodologia:

1. **Preparação dos Dados:**
   - Tratamento de valores ausentes
   - Normalização/padronização de variáveis numéricas
   - Codificação de variáveis categóricas
   - Divisão em conjuntos de treino (70%) e teste (30%)

2. **Treinamento e Otimização:**
   - Implementação dos algoritmos conforme vistos no curso
   - Otimização de hiperparâmetros via validação cruzada
   - Avaliação de desempenho no conjunto de teste

3. **Comparação de Modelos:**
   - Comparação do desempenho entre os diferentes algoritmos
   - Análise de vantagens e desvantagens de cada abordagem
   - Recomendação do melhor modelo para cada objetivo

4. **Interpretação dos Resultados:**
   - Análise da importância das variáveis em cada modelo
   - Interpretação das previsões e sua aplicabilidade prática
   - Identificação de insights para a gestão da fila de transplantes

## Alinhamento com o Conteúdo do Curso

Esta abordagem permite aplicar diretamente os algoritmos estudados no curso, demonstrando:

- Como diferentes algoritmos de classificação (KNN, Árvore de Decisão, Naive Bayes, Regressão Logística) se comportam com os mesmos dados
- Como técnicas de regularização (Ridge, LASSO) podem melhorar o desempenho dos modelos
- Como o clustering (K-means) pode complementar a análise supervisionada
- Como avaliar e comparar modelos usando métricas apropriadas

O projeto servirá como um estudo de caso abrangente que integra múltiplos conceitos e técnicas abordados ao longo do curso, aplicados a um problema real e relevante na área de saúde.
