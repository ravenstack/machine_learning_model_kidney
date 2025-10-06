# Instruções para Uso dos Modelos de Machine Learning para Transplante de Rins

Este documento fornece instruções para utilizar os modelos de machine learning desenvolvidos para análise de pacientes na fila de espera do transplante de rins.

## Estrutura de Arquivos

O projeto está organizado da seguinte forma:

1. **Análise Exploratória**
   - `exploratory_analysis.py`: Script para análise exploratória dos dados
   - `visualizacoes/`: Diretório com gráficos e visualizações da análise exploratória

2. **Preparação dos Dados**
   - `data_preparation.py`: Script para tratamento e preparação dos dados
   - `waitlist_kidney_brazil_processed.csv`: Dataset processado
   - `death_data.pkl` e `transplant_data.pkl`: Dados processados para os modelos

3. **Modelos Treinados**
   - `modelos_treinados/`: Diretório com os modelos treinados
   - Arquivos `.pkl` para cada algoritmo e objetivo

4. **Avaliação dos Modelos**
   - `model_evaluation.py`: Script para avaliação dos modelos
   - `avaliacao_modelos/`: Diretório com resultados da avaliação
   - `relatorio_avaliacao.md`: Relatório detalhado da avaliação

5. **Documentação**
   - `objetivos_modelo.md`: Definição dos objetivos e variáveis importantes
   - `instrucoes_uso.md`: Este documento

## Como Utilizar os Modelos

### Carregando e Utilizando os Modelos

Para utilizar os modelos treinados em novos dados, siga o exemplo abaixo:

```python
import pickle
import pandas as pd

# Carregar o modelo
with open('modelos_treinados/death_prediction_GradientBoosting_best.pkl', 'rb') as f:
    model = pickle.load(f)

# Carregar o preprocessador (necessário para novos dados)
with open('death_data.pkl', 'rb') as f:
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
probabilidades = model.predict_proba(X_novos_processados)[:, 1]
predicoes = model.predict(X_novos_processados)

# Adicionar resultados ao dataframe
novos_dados['probabilidade_obito'] = probabilidades
novos_dados['predicao_obito'] = predicoes

# Salvar resultados
novos_dados.to_csv('resultados_predicao.csv', index=False)
```

### Interpretação dos Resultados

- **Previsão de Morte na Fila**: 
  - 0 = Baixo risco de óbito
  - 1 = Alto risco de óbito
  - A coluna `probabilidade_obito` indica a probabilidade estimada de óbito

- **Previsão de Recebimento de Transplante**:
  - 0 = Baixa probabilidade de receber transplante
  - 1 = Alta probabilidade de receber transplante
  - A coluna `probabilidade_transplante` indica a probabilidade estimada de receber transplante

## Recomendações para Uso

1. **Modelo Recomendado**: Para ambas as tarefas, recomendamos o uso do modelo Gradient Boosting, que apresentou o melhor desempenho geral.

2. **Atualização Periódica**: Recomendamos retreinar os modelos periodicamente (a cada 6-12 meses) com dados atualizados para manter sua precisão.

3. **Uso Clínico**: Estes modelos devem ser utilizados como ferramentas de apoio à decisão, não como substitutos do julgamento clínico.

4. **Monitoramento**: Monitore o desempenho dos modelos ao longo do tempo, comparando as previsões com os resultados reais.

## Limitações

- Os modelos têm precisão moderada e devem ser usados com cautela.
- As previsões são baseadas apenas nas variáveis disponíveis no conjunto de dados original.
- Fatores externos não capturados nos dados podem influenciar os resultados reais.

## Contato para Suporte

Para dúvidas ou suporte adicional sobre o uso dos modelos, entre em contato com a equipe de desenvolvimento.
