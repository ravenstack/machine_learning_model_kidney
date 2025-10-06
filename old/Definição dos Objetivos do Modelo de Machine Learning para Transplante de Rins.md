# Definição dos Objetivos do Modelo de Machine Learning para Transplante de Rins

## 1. Identificação do Público que Necessita de Transplante

### Objetivo
Identificar o perfil demográfico e clínico dos pacientes que mais necessitam de transplante renal, com base nas características dos pacientes que têm maior probabilidade de falecer enquanto aguardam na fila.

### Variáveis Importantes (em ordem de relevância)
1. **age_at_list_registration**: Idade do paciente no momento do registro na lista
2. **diabetes**: Presença de diabetes (comorbidade)
3. **Blood_type_O**: Tipo sanguíneo O
4. **underline_disease_Outras**: Doença de base classificada como "Outras"
5. **prior_transplant_Não**: Ausência de transplante anterior
6. **sex_M**: Sexo masculino
7. **cPRA**: Percentual de Reatividade contra Painel (anticorpos)
8. **race_Branca**: Raça/etnia branca
9. **number_transfusion**: Número de transfusões recebidas
10. **underline_disease_HAS**: Hipertensão Arterial Sistêmica como doença de base

### Justificativa
Estas variáveis foram selecionadas com base na análise de importância para prever morte na fila, utilizando o método de informação mútua. A idade no registro, presença de diabetes e tipo sanguíneo O são os fatores mais determinantes para identificar pacientes com maior risco de óbito na fila de espera, o que indica maior necessidade de transplante.

### Métricas de Avaliação
- **Precisão (Precision)**: Proporção de pacientes corretamente identificados como de alto risco entre todos os classificados como alto risco
- **Sensibilidade (Recall)**: Proporção de pacientes de alto risco corretamente identificados
- **F1-Score**: Média harmônica entre precisão e sensibilidade
- **AUC-ROC**: Área sob a curva ROC, para avaliar a capacidade do modelo de distinguir entre pacientes de alto e baixo risco

## 2. Previsão de Recebimento de Transplante

### Objetivo
Prever quais pacientes têm maior probabilidade de receber um transplante de rim, com base em suas características clínicas e demográficas.

### Variáveis Importantes (em ordem de relevância)
1. **age_at_list_registration**: Idade do paciente no momento do registro na lista
2. **cPRA**: Percentual de Reatividade contra Painel (anticorpos)
3. **Blood_type_O**: Tipo sanguíneo O
4. **prior_transplant_Não**: Ausência de transplante anterior
5. **diabetes**: Presença de diabetes
6. **underline_disease_GNC**: Glomerulonefrite Crônica como doença de base
7. **Blood_type_A**: Tipo sanguíneo A
8. **underline_disease_Diabetes**: Diabetes como doença de base
9. **number_prior_transplant**: Número de transplantes anteriores
10. **sex_M**: Sexo masculino

### Justificativa
Estas variáveis foram selecionadas com base na análise de importância para prever recebimento de transplante, utilizando o método de informação mútua. A idade no registro e o cPRA são os fatores mais determinantes, seguidos pelo tipo sanguíneo e histórico de transplantes anteriores, que influenciam diretamente na compatibilidade e priorização.

### Métricas de Avaliação
- **Precisão (Precision)**: Proporção de pacientes corretamente previstos para receber transplante entre todos os classificados como prováveis receptores
- **Sensibilidade (Recall)**: Proporção de pacientes que receberam transplante e foram corretamente previstos pelo modelo
- **F1-Score**: Média harmônica entre precisão e sensibilidade
- **AUC-ROC**: Área sob a curva ROC, para avaliar a capacidade do modelo de distinguir entre pacientes que receberão ou não transplante

## 3. Previsão de Óbito na Fila de Espera

### Objetivo
Prever quais pacientes têm maior risco de falecer enquanto aguardam na fila de espera por um transplante renal.

### Variáveis Importantes (em ordem de relevância)
1. **age_at_list_registration**: Idade do paciente no momento do registro na lista
2. **diabetes**: Presença de diabetes (comorbidade)
3. **Blood_type_O**: Tipo sanguíneo O
4. **underline_disease_Outras**: Doença de base classificada como "Outras"
5. **prior_transplant_Não**: Ausência de transplante anterior
6. **sex_M**: Sexo masculino
7. **cPRA**: Percentual de Reatividade contra Painel (anticorpos)
8. **race_Branca**: Raça/etnia branca
9. **number_transfusion**: Número de transfusões recebidas
10. **time_on_Dialysis**: Tempo em diálise antes do registro na lista

### Justificativa
Estas variáveis foram selecionadas com base na análise de importância para prever morte na fila, utilizando o método de informação mútua. A idade avançada no registro e a presença de diabetes são fatores de risco conhecidos para mortalidade em pacientes renais crônicos, enquanto o tipo sanguíneo pode influenciar no tempo de espera e, consequentemente, no risco de óbito.

### Métricas de Avaliação
- **Precisão (Precision)**: Proporção de pacientes corretamente identificados como de alto risco de óbito entre todos os classificados como alto risco
- **Sensibilidade (Recall)**: Proporção de pacientes que faleceram e foram corretamente identificados pelo modelo
- **F1-Score**: Média harmônica entre precisão e sensibilidade
- **AUC-ROC**: Área sob a curva ROC, para avaliar a capacidade do modelo de distinguir entre pacientes com alto e baixo risco de óbito
- **Curvas de Sobrevivência**: Análise de Kaplan-Meier para avaliar o tempo até o evento (óbito)

## Abordagem Metodológica

Para cada um dos três objetivos, serão desenvolvidos modelos específicos:

1. **Modelos de Classificação**: Para identificar o público que necessita de transplante e prever recebimento de transplante
   - Random Forest
   - Gradient Boosting
   - Regressão Logística

2. **Modelos de Sobrevivência**: Para prever risco de óbito na fila
   - Cox Proportional Hazards
   - Random Survival Forest

Os modelos serão treinados com validação cruzada e otimização de hiperparâmetros para garantir o melhor desempenho possível. A interpretabilidade dos modelos será priorizada para fornecer insights acionáveis para a gestão da fila de transplantes.
