import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
import os

# Configurar visualização
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

# Criar diretório para salvar as visualizações
os.makedirs('visualizacoes', exist_ok=True)

# Carregar o dataset
df = pd.read_csv('/home/ubuntu/upload/waitlist_kidney_brazil.csv', encoding='latin1')

# Converter colunas de data para datetime
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# Análise de valores ausentes
missing_values = df.isnull().sum()
missing_percent = (missing_values / len(df)) * 100

# Salvar informações sobre valores ausentes
missing_info = pd.DataFrame({
    'Valores Ausentes': missing_values,
    'Porcentagem (%)': missing_percent
})
missing_info = missing_info[missing_info['Valores Ausentes'] > 0].sort_values('Porcentagem (%)', ascending=False)
missing_info.to_csv('visualizacoes/valores_ausentes.csv')

# Visualizar valores ausentes
plt.figure(figsize=(12, 6))
plt.bar(missing_info.index, missing_info['Porcentagem (%)'])
plt.title('Porcentagem de Valores Ausentes por Variável')
plt.xticks(rotation=90)
plt.ylabel('Porcentagem (%)')
plt.tight_layout()
plt.savefig('visualizacoes/valores_ausentes.png')

# Análise das variáveis alvo
target_vars = ['death', 'Transplant_Y_N']

for target in target_vars:
    plt.figure(figsize=(8, 6))
    df[target].value_counts().plot(kind='pie', autopct='%1.1f%%')
    plt.title(f'Distribuição de {target}')
    plt.ylabel('')
    plt.savefig(f'visualizacoes/distribuicao_{target}.png')

# Análise de variáveis categóricas importantes
categorical_vars = ['age_cat', 'race', 'sex', 'underline_disease', 'diabetes', 'Blood_type', 
                   'prior_transplant', 'cPRA_cat', 'patient_still_on_list']

for var in categorical_vars:
    plt.figure(figsize=(10, 6))
    df[var].value_counts().plot(kind='bar')
    plt.title(f'Distribuição de {var}')
    plt.ylabel('Contagem')
    plt.tight_layout()
    plt.savefig(f'visualizacoes/distribuicao_{var}.png')

# Análise de variáveis numéricas importantes
numerical_vars = ['age_at_list_registration', 'time_on_Dialysis', 'cPRA', 'Time_death', 'Time_Tx', 'time']

for var in numerical_vars:
    plt.figure(figsize=(10, 6))
    sns.histplot(df[var].dropna(), kde=True)
    plt.title(f'Distribuição de {var}')
    plt.xlabel(var)
    plt.ylabel('Contagem')
    plt.tight_layout()
    plt.savefig(f'visualizacoes/distribuicao_{var}.png')

# Análise de correlação entre variáveis numéricas
numerical_df = df[numerical_vars].copy()
correlation = numerical_df.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Matriz de Correlação - Variáveis Numéricas')
plt.tight_layout()
plt.savefig('visualizacoes/matriz_correlacao.png')

# Análise de importância de variáveis para morte na fila
# Selecionar variáveis para análise de importância
features_for_importance = [
    'age_at_list_registration', 'time_on_Dialysis', 'diabetes', 
    'cPRA', 'number_transfusion', 'number_prior_transplant'
]

# Converter variáveis categóricas para análise
categorical_for_encoding = ['race', 'sex', 'underline_disease', 'Blood_type', 'prior_transplant']
df_encoded = pd.get_dummies(df[categorical_for_encoding])

# Combinar variáveis numéricas e categóricas codificadas
X_importance = pd.concat([df[features_for_importance], df_encoded], axis=1)
X_importance = X_importance.fillna(X_importance.median())

# Calcular importância para morte na fila
y_death = df['death'].map({'Sim': 1, 'Não': 0})
mi_death = mutual_info_classif(X_importance, y_death)
mi_death_df = pd.DataFrame({'Variável': X_importance.columns, 'Importância': mi_death})
mi_death_df = mi_death_df.sort_values('Importância', ascending=False)
mi_death_df.to_csv('visualizacoes/importancia_variaveis_morte.csv', index=False)

# Visualizar importância para morte na fila
plt.figure(figsize=(12, 8))
sns.barplot(x='Importância', y='Variável', data=mi_death_df.head(20))
plt.title('Importância das Variáveis para Prever Morte na Fila')
plt.tight_layout()
plt.savefig('visualizacoes/importancia_variaveis_morte.png')

# Calcular importância para receber transplante
y_transplant = df['Transplant_Y_N'].map({'Sim': 1, 'Não': 0})
mi_transplant = mutual_info_classif(X_importance, y_transplant)
mi_transplant_df = pd.DataFrame({'Variável': X_importance.columns, 'Importância': mi_transplant})
mi_transplant_df = mi_transplant_df.sort_values('Importância', ascending=False)
mi_transplant_df.to_csv('visualizacoes/importancia_variaveis_transplante.csv', index=False)

# Visualizar importância para receber transplante
plt.figure(figsize=(12, 8))
sns.barplot(x='Importância', y='Variável', data=mi_transplant_df.head(20))
plt.title('Importância das Variáveis para Prever Recebimento de Transplante')
plt.tight_layout()
plt.savefig('visualizacoes/importancia_variaveis_transplante.png')

# Análise de relação entre variáveis categóricas e variáveis alvo
for cat_var in categorical_vars:
    # Relação com morte na fila
    plt.figure(figsize=(12, 6))
    cross_tab_death = pd.crosstab(df[cat_var], df['death'], normalize='index') * 100
    cross_tab_death.plot(kind='bar', stacked=False)
    plt.title(f'Relação entre {cat_var} e Morte na Fila')
    plt.ylabel('Porcentagem (%)')
    plt.legend(title='Morte')
    plt.tight_layout()
    plt.savefig(f'visualizacoes/relacao_{cat_var}_morte.png')
    
    # Relação com recebimento de transplante
    plt.figure(figsize=(12, 6))
    cross_tab_tx = pd.crosstab(df[cat_var], df['Transplant_Y_N'], normalize='index') * 100
    cross_tab_tx.plot(kind='bar', stacked=False)
    plt.title(f'Relação entre {cat_var} e Recebimento de Transplante')
    plt.ylabel('Porcentagem (%)')
    plt.legend(title='Transplante')
    plt.tight_layout()
    plt.savefig(f'visualizacoes/relacao_{cat_var}_transplante.png')

# Salvar resumo das variáveis mais importantes
with open('visualizacoes/resumo_variaveis_importantes.txt', 'w') as f:
    f.write("VARIÁVEIS IMPORTANTES PARA PREVER MORTE NA FILA:\n")
    f.write(mi_death_df.head(15).to_string(index=False))
    f.write("\n\nVARIÁVEIS IMPORTANTES PARA PREVER RECEBIMENTO DE TRANSPLANTE:\n")
    f.write(mi_transplant_df.head(15).to_string(index=False))

print("Análise exploratória concluída. Resultados salvos no diretório 'visualizacoes'.")
