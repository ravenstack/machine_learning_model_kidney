# Modelo de Machine Learning para Pacientes na Fila de Transplante de Rins

---

## Objetivos do Projeto

- Prever o risco de óbito na fila de espera
- Prever a chance de receber transplante
- Identificar perfis de pacientes com características similares
- Comparar o desempenho de diferentes algoritmos de machine learning

---

## Conjunto de Dados

- **Fonte**: Dados de pacientes na fila de transplante de rins no Brasil
- **Tamanho**: 48.153 registros
- **Variáveis**: 53 características por paciente
- **Período**: Múltiplos anos de acompanhamento

---

## Variáveis Mais Importantes

### Para Prever Morte na Fila:
1. Idade no registro (age_at_list_registration)
2. Diabetes
3. Tipo sanguíneo (Blood_type)
4. Doença de base (underline_disease)
5. Tempo em diálise (time_on_Dialysis)

### Para Prever Recebimento de Transplante:
1. Idade no registro (age_at_list_registration)
2. cPRA (Percentual de Reatividade contra Painel)
3. Tipo sanguíneo (Blood_type)
4. Transplante anterior (prior_transplant)
5. Diabetes

---

## Metodologia

1. **Preparação dos Dados**
   - Tratamento de valores ausentes
   - Normalização de variáveis numéricas
   - Codificação de variáveis categóricas
   - Divisão em conjuntos de treino (70%) e teste (30%)

2. **Algoritmos Implementados**
   - KNN (K-Nearest Neighbors)
   - Árvore de Decisão
   - Naive Bayes
   - Regressão Logística
   - Ridge Classifier
   - K-means (clustering)

---

## Árvore de Decisão: Morte na Fila

![Árvore de Decisão para Morte na Fila](/home/ubuntu/arvores_decisao/arvore_simplificada_morte_na_fila.png)

- **Principais fatores**: Idade e tempo em diálise
- **Acurácia**: 75,70%
- **Interpretação**: Pacientes com idade > 45,5 anos e tempo em diálise > 6,5 anos têm maior risco

---

## Árvore de Decisão: Recebimento de Transplante

![Árvore de Decisão para Recebimento de Transplante](/home/ubuntu/arvores_decisao/arvore_simplificada_recebimento_transplante.png)

- **Principais fatores**: Idade e cPRA
- **Acurácia**: 72,92%
- **Interpretação**: Pacientes jovens (< 18,5 anos) com baixo cPRA (≤ 10,5) têm maior chance

---

## Comparação de Desempenho: Morte na Fila

| Modelo | AUC | Acurácia | Precisão | Recall | F1-Score |
|--------|-----|----------|----------|--------|----------|
| KNN | 0.5630 | 0.7336 | 0.3017 | 0.0833 | 0.1306 |
| Árvore de Decisão | 0.6209 | 0.7597 | 0.2000 | 0.0003 | 0.0006 |
| Naive Bayes | 0.6043 | 0.7007 | 0.3269 | 0.2330 | 0.2721 |
| Regressão Logística | 0.6231 | 0.7599 | 0.3333 | 0.0003 | 0.0006 |
| Ridge Classifier | 0.6232 | 0.7599 | 0.0000 | 0.0000 | 0.0000 |

**Melhor modelo**: Ridge Classifier (AUC: 0.6232)

---

## Comparação de Desempenho: Recebimento de Transplante

| Modelo | AUC | Acurácia | Precisão | Recall | F1-Score |
|--------|-----|----------|----------|--------|----------|
| KNN | 0.6163 | 0.6940 | 0.4261 | 0.2107 | 0.2820 |
| Árvore de Decisão | 0.6475 | 0.7240 | 0.6755 | 0.0621 | 0.1138 |
| Naive Bayes | 0.6327 | 0.6767 | 0.4232 | 0.3684 | 0.3939 |
| Regressão Logística | 0.6610 | 0.7226 | 0.5602 | 0.1265 | 0.2063 |
| Ridge Classifier | 0.6606 | 0.7226 | 0.5827 | 0.0966 | 0.1657 |

**Melhor modelo**: Regressão Logística (AUC: 0.6610)

---

## Clustering: Perfis de Pacientes

- **Número ideal de clusters**: 2
- **Método de determinação**: Silhouette Score
- **Aplicação**: Identificação de grupos naturais de pacientes com características similares
- **Utilidade**: Estratégias de tratamento personalizadas e alocação de recursos

---

## Vantagens e Desvantagens dos Algoritmos

### KNN
- ✅ Simples de implementar
- ❌ Sensível à escala dos dados

### Árvore de Decisão
- ✅ Fácil interpretação
- ❌ Tendência a overfitting

### Naive Bayes
- ✅ Rápido e eficiente para dados categóricos
- ❌ Assume independência entre variáveis

### Regressão Logística
- ✅ Boa interpretabilidade, fornece probabilidades
- ❌ Assume relação linear

### Ridge Classifier
- ✅ Regularização L2 controla overfitting
- ❌ Ainda assume relação linear

---

## Conclusões

1. Para prever morte na fila, o **Ridge Classifier** apresentou melhor desempenho
2. Para prever recebimento de transplante, a **Regressão Logística** foi superior
3. A **idade** é o fator mais importante em ambas as previsões
4. Modelos com regularização tiveram melhor desempenho geral
5. As árvores de decisão oferecem melhor interpretabilidade

---

## Aplicações Práticas

- Apoio à decisão na gestão da fila de transplantes
- Identificação precoce de pacientes com maior risco
- Alocação mais eficiente de órgãos
- Estratégias de tratamento personalizadas
- Redução da mortalidade na fila de espera

---

## Limitações e Trabalhos Futuros

- Desempenho moderado dos modelos indica espaço para melhorias
- Inclusão de mais variáveis clínicas poderia aumentar a precisão
- Técnicas mais avançadas como Deep Learning poderiam ser exploradas
- Validação externa com dados de outros centros/países
- Implementação de um sistema de monitoramento contínuo

---

## Obrigado!

**Modelo de Machine Learning para Pacientes na Fila de Transplante de Rins**

Baseado nos algoritmos estudados no curso
