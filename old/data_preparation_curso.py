import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

# Carregar o dataset
print("Carregando o dataset...")
df = pd.read_csv('/home/ubuntu/upload/waitlist_kidney_brazil.csv', encoding='latin1')

# Converter colunas de data para datetime
print("Convertendo colunas de data...")
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df['date_acutal'] = pd.to_datetime(df['date_acutal'], errors='coerce')

# Verificar valores ausentes
print("Verificando valores ausentes...")
missing_values = df.isnull().sum()
print(f"Colunas com valores ausentes:\n{missing_values[missing_values > 0]}")

# Tratamento de valores ausentes
print("Tratando valores ausentes...")

# Para time_on_Dialysis (tempo em diálise), vamos preencher com a mediana
df['time_on_Dialysis'] = df['time_on_Dialysis'].fillna(df['time_on_Dialysis'].median())

# Para number_gestation (número de gestações), vamos preencher com 0 para homens e mediana para mulheres
median_gestation = df[df['sex'] == 'F']['number_gestation'].median()
df.loc[df['sex'] == 'M', 'number_gestation'] = df.loc[df['sex'] == 'M', 'number_gestation'].fillna(0)
df.loc[df['sex'] == 'F', 'number_gestation'] = df.loc[df['sex'] == 'F', 'number_gestation'].fillna(median_gestation)

# Para chagas, anti.HCV e agHBs, vamos preencher com o valor mais frequente (moda)
df['chagas'] = df['chagas'].fillna(df['chagas'].mode()[0])
df['anti.HCV'] = df['anti.HCV'].fillna(df['anti.HCV'].mode()[0])
df['agHBs'] = df['agHBs'].fillna(df['agHBs'].mode()[0])

# Para razon_removed, vamos preencher apenas para os registros onde removed_list é "Sim"
df.loc[df['removed_list'] == 'Sim', 'razon_removed'] = df.loc[df['removed_list'] == 'Sim', 'razon_removed'].fillna("Não especificado")

# Verificar valores ausentes após tratamento
print("Verificando valores ausentes após tratamento...")
missing_values_after = df.isnull().sum()
print(f"Colunas com valores ausentes após tratamento:\n{missing_values_after[missing_values_after > 0]}")

# Preparar variáveis para os modelos
print("Preparando variáveis para os modelos...")

# Definir variáveis para cada objetivo com base na análise de importância
# 1. Variáveis para prever morte na fila
death_features = [
    'age_at_list_registration', 'diabetes', 'Blood_type', 'underline_disease', 
    'prior_transplant', 'sex', 'cPRA', 'race', 'number_transfusion', 
    'time_on_Dialysis'
]

# 2. Variáveis para prever recebimento de transplante
transplant_features = [
    'age_at_list_registration', 'cPRA', 'Blood_type', 'prior_transplant', 
    'diabetes', 'underline_disease', 'number_prior_transplant', 'sex', 
    'race', 'time_on_Dialysis'
]

# Preparar variáveis alvo (target)
print("Preparando variáveis alvo...")
df['death_binary'] = df['death'].map({'Sim': 1, 'Não': 0})
df['transplant_binary'] = df['Transplant_Y_N'].map({'Sim': 1, 'Não': 0})

# Identificar variáveis numéricas e categóricas
numerical_features = [
    'age_at_list_registration', 'time_on_Dialysis', 'cPRA', 
    'number_transfusion', 'number_prior_transplant'
]

categorical_features = [
    'Blood_type', 'underline_disease', 'prior_transplant', 
    'sex', 'race', 'diabetes'
]

# Criar subconjuntos de dados para cada objetivo
print("Criando subconjuntos de dados para cada objetivo...")

# Para morte na fila
death_data = df[death_features + ['death_binary']].copy()
death_data = death_data.dropna()  # Remover linhas com valores ausentes
X_death = death_data.drop('death_binary', axis=1)
y_death = death_data['death_binary']

# Para recebimento de transplante
transplant_data = df[transplant_features + ['transplant_binary']].copy()
transplant_data = transplant_data.dropna()  # Remover linhas com valores ausentes
X_transplant = transplant_data.drop('transplant_binary', axis=1)
y_transplant = transplant_data['transplant_binary']

# Dividir os dados em conjuntos de treino e teste
print("Dividindo os dados em conjuntos de treino e teste...")
X_death_train, X_death_test, y_death_train, y_death_test = train_test_split(
    X_death, y_death, test_size=0.3, random_state=42, stratify=y_death
)

X_transplant_train, X_transplant_test, y_transplant_train, y_transplant_test = train_test_split(
    X_transplant, y_transplant, test_size=0.3, random_state=42, stratify=y_transplant
)

# Criar preprocessadores para cada conjunto de dados
print("Criando preprocessadores para cada conjunto de dados...")

# Preprocessador para morte na fila
death_preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), [col for col in numerical_features if col in X_death.columns]),
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
        ]), [col for col in categorical_features if col in X_death.columns])
    ]
)

# Preprocessador para recebimento de transplante
transplant_preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), [col for col in numerical_features if col in X_transplant.columns]),
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
        ]), [col for col in categorical_features if col in X_transplant.columns])
    ]
)

# Aplicar preprocessamento
print("Aplicando preprocessamento...")
X_death_train_processed = death_preprocessor.fit_transform(X_death_train)
X_death_test_processed = death_preprocessor.transform(X_death_test)

X_transplant_train_processed = transplant_preprocessor.fit_transform(X_transplant_train)
X_transplant_test_processed = transplant_preprocessor.transform(X_transplant_test)

# Salvar os dados processados
print("Salvando os dados processados...")
import pickle

# Salvar os dados de morte na fila
with open('/home/ubuntu/death_data_curso.pkl', 'wb') as f:
    pickle.dump({
        'X_train': X_death_train_processed,
        'X_test': X_death_test_processed,
        'y_train': y_death_train.values,
        'y_test': y_death_test.values,
        'preprocessor': death_preprocessor,
        'feature_names': X_death.columns.tolist()
    }, f)

# Salvar os dados de recebimento de transplante
with open('/home/ubuntu/transplant_data_curso.pkl', 'wb') as f:
    pickle.dump({
        'X_train': X_transplant_train_processed,
        'X_test': X_transplant_test_processed,
        'y_train': y_transplant_train.values,
        'y_test': y_transplant_test.values,
        'preprocessor': transplant_preprocessor,
        'feature_names': X_transplant.columns.tolist()
    }, f)

# Salvar o dataset original tratado
df.to_csv('/home/ubuntu/waitlist_kidney_brazil_processed_curso.csv', index=False)

# Salvar dados para clustering
# Para clustering, vamos usar todas as variáveis numéricas após normalização
clustering_features = numerical_features.copy()
X_clustering = df[clustering_features].copy()
X_clustering = X_clustering.dropna()

# Preprocessador para clustering
clustering_preprocessor = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Aplicar preprocessamento para clustering
X_clustering_processed = clustering_preprocessor.fit_transform(X_clustering)

# Salvar os dados para clustering
with open('/home/ubuntu/clustering_data_curso.pkl', 'wb') as f:
    pickle.dump({
        'X': X_clustering_processed,
        'preprocessor': clustering_preprocessor,
        'feature_names': X_clustering.columns.tolist()
    }, f)

print("Preparação dos dados concluída com sucesso!")
print(f"Dimensões dos dados para morte na fila: X_train={X_death_train_processed.shape}, X_test={X_death_test_processed.shape}")
print(f"Dimensões dos dados para recebimento de transplante: X_train={X_transplant_train_processed.shape}, X_test={X_transplant_test_processed.shape}")
print(f"Dimensões dos dados para clustering: X={X_clustering_processed.shape}")

# Documentar o processo de preparação dos dados
with open('/home/ubuntu/preparacao_dados_curso.md', 'w') as f:
    f.write("# Documentação da Preparação dos Dados\n\n")
    
    f.write("## 1. Tratamento de Valores Ausentes\n\n")
    f.write("- **time_on_Dialysis**: Preenchido com a mediana\n")
    f.write("- **number_gestation**: Preenchido com 0 para homens e mediana para mulheres\n")
    f.write("- **chagas, anti.HCV, agHBs**: Preenchidos com o valor mais frequente (moda)\n")
    f.write("- **razon_removed**: Preenchido apenas para registros onde removed_list é 'Sim'\n\n")
    
    f.write("## 2. Normalização e Padronização\n\n")
    f.write("- Variáveis numéricas padronizadas usando StandardScaler\n")
    f.write("- Variáveis categóricas codificadas usando OneHotEncoder\n\n")
    
    f.write("## 3. Divisão dos Dados\n\n")
    f.write("- Conjuntos de treino (70%) e teste (30%)\n")
    f.write("- Estratificação mantida para garantir distribuição proporcional das classes\n\n")
    
    f.write("## 4. Conjuntos de Dados Criados\n\n")
    f.write(f"- **Morte na fila**: {X_death_train_processed.shape[0]} amostras de treino, {X_death_test_processed.shape[0]} amostras de teste\n")
    f.write(f"- **Recebimento de transplante**: {X_transplant_train_processed.shape[0]} amostras de treino, {X_transplant_test_processed.shape[0]} amostras de teste\n")
    f.write(f"- **Clustering**: {X_clustering_processed.shape[0]} amostras\n\n")
    
    f.write("## 5. Considerações para os Algoritmos\n\n")
    f.write("- **KNN**: Dados normalizados para garantir que a distância euclidiana seja significativa\n")
    f.write("- **Árvore de Decisão**: Não requer normalização, mas se beneficia de dados bem preparados\n")
    f.write("- **Naive Bayes**: Dados categóricos codificados adequadamente\n")
    f.write("- **Regressão Logística**: Variáveis numéricas padronizadas para convergência mais rápida\n")
    f.write("- **K-means**: Dados normalizados para evitar que variáveis com escalas maiores dominem o agrupamento\n")
