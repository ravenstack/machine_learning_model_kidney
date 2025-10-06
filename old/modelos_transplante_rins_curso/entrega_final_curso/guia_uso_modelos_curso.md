# Guia de Uso dos Modelos de Machine Learning para Transplante de Rins

Este documento fornece instruções para utilizar os modelos de machine learning desenvolvidos para análise de pacientes na fila de espera do transplante de rins, utilizando os algoritmos estudados no curso.

## Estrutura de Arquivos

O projeto está organizado da seguinte forma:

1. **Análise e Preparação dos Dados**
   - `data_preparation_curso.py`: Script para tratamento e preparação dos dados
   - `preparacao_dados_curso.md`: Documentação do processo de preparação
   - `waitlist_kidney_brazil_processed_curso.csv`: Dataset processado

2. **Modelos Treinados**
   - `modelos_curso/`: Diretório com todos os modelos treinados
   - Arquivos `.pkl` para cada algoritmo (KNN, Árvore de Decisão, Naive Bayes, etc.)

3. **Avaliação e Comparação**
   - `model_training_curso.py`: Script para treinamento e avaliação dos modelos
   - `modelos_curso/relatorio_avaliacao_curso.md`: Relatório detalhado da avaliação
   - `modelos_curso/metrics_comparison_*.png`: Gráficos comparativos dos modelos
   - `modelos_curso/confusion_matrix_*.png`: Matrizes de confusão para cada modelo

4. **Clustering**
   - `modelos_curso/kmeans_clustering.pkl`: Modelo de clustering K-means
   - `modelos_curso/kmeans_cluster_centers.csv`: Centros dos clusters identificados
   - `modelos_curso/kmeans_elbow_method.png`: Gráfico para determinação do número ideal de clusters

5. **Documentação**
   - `mapeamento_algoritmos.md`: Mapeamento dos algoritmos do curso
   - `objetivos_modelo_curso.md`: Definição dos objetivos e métricas
   - `variaveis_importantes.md`: Análise das variáveis mais relevantes

## Como Utilizar os Modelos

### Carregando e Utilizando os Modelos Treinados

Para utilizar os modelos treinados em novos dados, siga o exemplo abaixo:

```python
import pickle
import pandas as pd

# Carregar o modelo (exemplo com o melhor modelo para previsão de morte na fila)
with open('modelos_curso/death_prediction_RidgeClassifier_best.pkl', 'rb') as f:
    model = pickle.load(f)

# Carregar o preprocessador (necessário para novos dados)
with open('death_data_curso.pkl', 'rb') as f:
    data = pickle.load(f)
    preprocessor = data['preprocessor']

# Preparar novos dados (exemplo)
# Certifique-se de que os novos dados tenham as mesmas colunas que os dados de treinamento
novos_dados = pd.read_csv('novos_pacientes.csv', encoding='latin1')

# Selecionar as variáveis relevantes
variaveis = ['age_at_list_registration', 'diabetes', 'Blood_type', 'underline_disease', 
             'prior_transplant', 'sex', 'cPRA', 'race', 'number_transfusion', 
             'time_on_Dialysis']
             
X_novos = novos_dados[variaveis]

# Aplicar o preprocessamento
X_novos_processados = preprocessor.transform(X_novos)

# Fazer previsões
predicoes = model.predict(X_novos_processados)

# Para modelos que suportam predict_proba
try:
    probabilidades = model.predict_proba(X_novos_processados)[:, 1]
    novos_dados['probabilidade'] = probabilidades
except:
    # Para RidgeClassifier que não tem predict_proba
    scores = model.decision_function(X_novos_processados)
    novos_dados['score'] = scores

# Adicionar resultados ao dataframe
novos_dados['predicao'] = predicoes

# Salvar resultados
novos_dados.to_csv('resultados_predicao.csv', index=False)
```

### Utilizando o Modelo de Clustering

```python
import pickle
import pandas as pd
import numpy as np

# Carregar o modelo de clustering
with open('modelos_curso/kmeans_clustering.pkl', 'rb') as f:
    kmeans = pickle.load(f)

# Carregar o preprocessador para clustering
with open('clustering_data_curso.pkl', 'rb') as f:
    data = pickle.load(f)
    preprocessor = data['preprocessor']
    feature_names = data['feature_names']

# Preparar novos dados
novos_dados = pd.read_csv('novos_pacientes.csv', encoding='latin1')
X_clustering = novos_dados[feature_names].copy()

# Aplicar preprocessamento
X_clustering_processado = preprocessor.transform(X_clustering)

# Prever clusters
clusters = kmeans.predict(X_clustering_processado)

# Adicionar cluster ao dataframe
novos_dados['cluster'] = clusters

# Salvar resultados
novos_dados.to_csv('resultados_clustering.csv', index=False)
```

## Comparação dos Algoritmos Implementados

### Previsão de Morte na Fila

O melhor modelo para previsão de morte na fila foi o **RidgeClassifier**, com as seguintes métricas:
- AUC: 0.6232
- Acurácia: 0.7599

Comparação com outros algoritmos:
- **KNN**: AUC = 0.5630, Acurácia = 0.7336
- **Árvore de Decisão**: AUC = 0.6209, Acurácia = 0.7597
- **Naive Bayes**: AUC = 0.6043, Acurácia = 0.7007
- **Regressão Logística**: AUC = 0.6231, Acurácia = 0.7599

### Previsão de Recebimento de Transplante

O melhor modelo para previsão de recebimento de transplante foi a **Regressão Logística**, com as seguintes métricas:
- AUC: 0.6610
- Acurácia: 0.7226

Comparação com outros algoritmos:
- **KNN**: AUC = 0.6163, Acurácia = 0.6940
- **Árvore de Decisão**: AUC = 0.6475, Acurácia = 0.7240
- **Naive Bayes**: AUC = 0.6327, Acurácia = 0.6767
- **RidgeClassifier**: AUC = 0.6606, Acurácia = 0.7226

## Insights e Conclusões

1. **Comparação de Algoritmos**: Os algoritmos com regularização (Ridge e Regressão Logística) apresentaram melhor desempenho geral, sugerindo que o controle de overfitting é importante para este problema.

2. **Variáveis Importantes**: As variáveis mais relevantes para as previsões incluem:
   - Idade no momento do registro na lista
   - Presença de diabetes
   - Tipo sanguíneo
   - cPRA (Percentual de Reatividade contra Painel)

3. **Clustering**: A análise de clustering identificou 2 perfis distintos de pacientes, o que pode ser útil para estratégias de tratamento personalizadas.

4. **Limitações**: Os modelos apresentam desempenho moderado, indicando que há espaço para melhorias, possivelmente com a inclusão de mais variáveis ou técnicas mais avançadas.

## Aplicação Prática no Contexto do Curso

Este projeto demonstra a aplicação prática dos algoritmos estudados no curso em um problema real e relevante. A comparação entre os diferentes algoritmos permite compreender melhor suas vantagens e desvantagens:

- **KNN**: Simples de implementar, mas sensível à escala dos dados e dimensionalidade.
- **Árvore de Decisão**: Fácil interpretação, captura relações não-lineares, mas tende ao overfitting.
- **Naive Bayes**: Rápido e eficiente para dados categóricos, mas assume independência entre variáveis.
- **Regressão Logística**: Boa interpretabilidade, fornece probabilidades, mas assume relação linear.
- **Ridge**: Regularização L2 ajuda a controlar overfitting, bom para dados com multicolinearidade.
- **K-means**: Eficiente para identificar grupos naturais nos dados, mas sensível à inicialização.

Os modelos desenvolvidos podem ser utilizados como ferramentas de apoio à decisão na gestão da fila de transplantes, contribuindo para uma alocação mais eficiente de órgãos e para a redução da mortalidade na fila de espera.
