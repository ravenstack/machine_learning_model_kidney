# Mapeamento de Algoritmos do Curso para o Modelo de Transplante de Rins

## Algoritmos de Classificação
1. **KNN (K-Nearest Neighbors)**
   - Aula 5 (6/3)
   - Implementações em Python e R
   - Aplicação: Classificação de pacientes com risco de óbito e chance de receber transplante
   - Vantagens: Simples de implementar, eficaz para dados bem distribuídos
   - Desvantagens: Sensível a escala e dimensionalidade dos dados

2. **Árvore de Decisão**
   - Aula 6 (13/3)
   - Implementações em Python e R
   - Aplicação: Identificação de fatores determinantes para óbito e recebimento de transplante
   - Vantagens: Fácil interpretação, captura relações não-lineares
   - Desvantagens: Tendência a overfitting

3. **Naive Bayes**
   - Aula 7 (20/3)
   - Implementações em Python e R
   - Aplicação: Classificação probabilística de pacientes
   - Vantagens: Bom para dados categóricos, rápido treinamento
   - Desvantagens: Pressupõe independência entre variáveis

## Algoritmos de Regressão
1. **Regressão Logística**
   - Aula 12 (8/5)
   - Implementações em Python e R
   - Aplicação: Modelagem da probabilidade de óbito e recebimento de transplante
   - Vantagens: Interpretabilidade, fornece probabilidades
   - Desvantagens: Assume relação linear entre variáveis

2. **Regressão Ridge e LASSO**
   - Aula 11 (24/4)
   - Implementações em Python e R
   - Aplicação: Regressão com regularização para evitar overfitting
   - Vantagens: Controle de complexidade, seleção de variáveis (LASSO)
   - Desvantagens: Requer ajuste de hiperparâmetros

## Algoritmos de Clustering
1. **K-means**
   - Aula 9 (10/4)
   - Implementações em Python e R
   - Aplicação: Agrupamento de pacientes com perfis similares
   - Vantagens: Simples e eficiente para grandes conjuntos de dados
   - Desvantagens: Sensível a outliers, requer definição prévia de K

## Outros Algoritmos e Técnicas
1. **Gradiente Descendente**
   - Aula 10 (17/4)
   - Implementação em Python
   - Aplicação: Otimização de parâmetros em modelos de regressão
   - Vantagens: Base para muitos algoritmos de aprendizado
   - Desvantagens: Pode convergir para mínimos locais

2. **Aprendizado por Reforço**
   - Aula 13 (15/5)
   - Implementações em Python e R
   - Aplicação: Potencial uso para otimização de políticas de alocação de órgãos
   - Vantagens: Aprendizado sequencial, adaptativo
   - Desvantagens: Complexidade de implementação para este caso

3. **Sistemas de Recomendação**
   - Aula 14 (22/5)
   - Implementações em Python e R
   - Aplicação: Potencial uso para recomendação de tratamentos ou priorização
   - Vantagens: Personalização baseada em similaridades
   - Desvantagens: Requer dados de interação/feedback

## Estratégia de Implementação para o Modelo de Transplante de Rins

Para os objetivos de prever morte na fila e chance de receber transplante, implementaremos:

1. **Modelos de Classificação Primários:**
   - KNN
   - Árvore de Decisão
   - Naive Bayes
   - Regressão Logística

2. **Modelos com Regularização:**
   - Ridge e LASSO (adaptados para classificação)

3. **Análise de Agrupamento Complementar:**
   - K-means para identificar perfis de pacientes similares

4. **Comparação de Desempenho:**
   - Métricas de avaliação: Acurácia, Precisão, Recall, F1-Score, AUC-ROC
   - Visualização comparativa dos resultados
   - Análise de importância de variáveis em cada modelo
