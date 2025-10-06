# Documentação da Preparação dos Dados

## 1. Tratamento de Valores Ausentes

- **time_on_Dialysis**: Preenchido com a mediana
- **number_gestation**: Preenchido com 0 para homens e mediana para mulheres
- **chagas, anti.HCV, agHBs**: Preenchidos com o valor mais frequente (moda)
- **razon_removed**: Preenchido apenas para registros onde removed_list é 'Sim'

## 2. Normalização e Padronização

- Variáveis numéricas padronizadas usando StandardScaler
- Variáveis categóricas codificadas usando OneHotEncoder

## 3. Divisão dos Dados

- Conjuntos de treino (70%) e teste (30%)
- Estratificação mantida para garantir distribuição proporcional das classes

## 4. Conjuntos de Dados Criados

- **Morte na fila**: 33707 amostras de treino, 14446 amostras de teste
- **Recebimento de transplante**: 33707 amostras de treino, 14446 amostras de teste
- **Clustering**: 48153 amostras

## 5. Considerações para os Algoritmos

- **KNN**: Dados normalizados para garantir que a distância euclidiana seja significativa
- **Árvore de Decisão**: Não requer normalização, mas se beneficia de dados bem preparados
- **Naive Bayes**: Dados categóricos codificados adequadamente
- **Regressão Logística**: Variáveis numéricas padronizadas para convergência mais rápida
- **K-means**: Dados normalizados para evitar que variáveis com escalas maiores dominem o agrupamento
