# 🧬 Previsão de Risco de Óbito na Fila de Transplante Renal

## 🚀 Visão Geral do Projeto

Este projeto de Machine Learning tem como objetivo **prever o risco de morte** de pacientes na fila de transplante renal. O modelo visa identificar pacientes com maior vulnerabilidade, fornecendo uma base de dados preditiva para auxiliar em intervenções clínicas proativas e melhorias nos protocolos de regulação da fila.

## 🎯 Objetivo Geral

Prever o risco de morte na fila usando variáveis clínicas e demográficas dos pacientes, servindo como ponto de partida para intervenções e melhorias no sistema de regulação.

## 📊 Variáveis Chave

O modelo utiliza uma combinação de variáveis clínicas e demográficas para realizar as previsões:

* Idade no cadastro
* Diabetes (sim/não)
* Tempo em diálise
* Painel de anticorpos (cPRA)
* Tipo sanguíneo
* Doença de base
* Sexo, raça, número de transfusões, etc

## 🛠️ Metodologia e Abordagem

### Modelos de Machine Learning Testados:

Serão avaliados modelos de classificação binária focados na identificação do risco:
* Árvores de Decisão
* Gradient Boosting
* Regressão Logística

### Métricas de Avaliação:

O foco é garantir que os pacientes de alto risco sejam corretamente identificados (minimizar Falsos Negativos), portanto, métricas de precisão serão cruciais:
* AUC (Area Under the Curve)
* Recall
* F1-Score

## 🗓️ Etapas do Desenvolvimento

As fases iniciais do projeto incluem:

1.  Análise exploratória de dados e entendimento do público principal de risco.
2.  Análise de Correlação entre variáveis e causas principais de mortalidade.
3.  Modelagem preditiva (treinamento e otimização dos modelos listados acima).
4.  Interpretação de resultados e documentação da entrega (explicabilidade do modelo).

## 💡 Resultados Esperados

O produto final deve identificar perfis de maior risco e variáveis-chave que podem ser usadas para orientar intervenções clínicas e políticas de alocação de recursos.

