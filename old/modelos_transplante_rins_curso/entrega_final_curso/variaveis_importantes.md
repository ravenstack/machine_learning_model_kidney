# Variáveis Importantes para o Modelo de Machine Learning

## Variáveis para Prever Morte na Fila

| Variável | Importância |
|----------|-------------|
| age_at_list_registration | 0.015821 |
| diabetes | 0.012902 |
| Blood_type_O | 0.006990 |
| underline_disease_Outras | 0.005885 |
| prior_transplant_Não | 0.005823 |
| cPRA | 0.005025 |
| race_Branca | 0.004834 |
| sex_M | 0.004680 |
| underline_disease_Diabetes | 0.004373 |
| sex_F | 0.004113 |
| underline_disease_GNC | 0.003432 |
| time_on_Dialysis | 0.002585 |
| number_prior_transplant | 0.002361 |
| race_Parda | 0.002359 |
| Blood_type_A | 0.001929 |

## Variáveis para Prever Recebimento de Transplante

| Variável | Importância |
|----------|-------------|
| age_at_list_registration | 0.026709 |
| cPRA | 0.012825 |
| Blood_type_O | 0.006319 |
| Blood_type_A | 0.006122 |
| sex_M | 0.005399 |
| race_Branca | 0.005130 |
| diabetes | 0.004936 |
| underline_disease_GNC | 0.004838 |
| number_prior_transplant | 0.004668 |
| prior_transplant_Não | 0.004525 |
| underline_disease_HAS | 0.003757 |
| time_on_Dialysis | 0.002945 |
| underline_disease_Outras | 0.002680 |
| number_transfusion | 0.001965 |
| underline_disease_Diabetes | 0.001551 |

## Justificativa da Seleção de Variáveis

As variáveis foram selecionadas com base na análise de informação mútua, que mede a dependência entre as variáveis e o alvo. Este método é particularmente adequado para os algoritmos que serão implementados (KNN, Árvore de Decisão, Naive Bayes, etc.) pois não assume linearidade nas relações e pode capturar interações complexas entre as variáveis.

### Considerações para Diferentes Algoritmos

- **KNN**: Sensível à escala das variáveis, portanto a normalização será crucial.
- **Árvore de Decisão**: Capaz de selecionar automaticamente as variáveis mais relevantes, mas pode se beneficiar de uma pré-seleção.
- **Naive Bayes**: Assume independência entre variáveis, o que pode não ser verdadeiro para todas as variáveis selecionadas.
- **Regressão Logística**: Beneficia-se de variáveis com relação linear com o alvo.
- **Ridge e LASSO**: Realizam regularização e seleção de variáveis, respectivamente.

## Recomendação Final de Variáveis

Com base na análise e considerando os algoritmos a serem implementados, recomendamos utilizar as seguintes variáveis:

### Para Prever Morte na Fila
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

### Para Prever Recebimento de Transplante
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
