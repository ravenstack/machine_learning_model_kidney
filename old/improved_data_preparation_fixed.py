import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Criar diretório para salvar resultados
os.makedirs('resultados_melhorados', exist_ok=True)

# Carregar dados
print("Carregando dados...")
df = pd.read_csv('/home/ubuntu/upload/waitlist_kidney_brazil.csv', encoding='latin1')
print(f"Conjunto de dados carregado com {df.shape[0]} linhas e {df.shape[1]} colunas.")

# Análise exploratória inicial
print("\nAnalisando dados...")
print(f"Colunas no conjunto de dados: {df.columns.tolist()}")

# Verificar valores ausentes
missing_values = df.isnull().sum()
print("\nValores ausentes por coluna:")
print(missing_values[missing_values > 0])

# Preparar variáveis alvo
print("\nPreparando variáveis alvo...")
df['death_binary'] = df['death'].map({'Sim': 1, 'Não': 0})
df['transplant_binary'] = df['Transplant_Y_N'].map({'Sim': 1, 'Não': 0})

# Verificar distribuição das classes
print("\nDistribuição das classes:")
print(f"Morte na fila: {df['death_binary'].value_counts(normalize=True)}")
print(f"Recebimento de transplante: {df['transplant_binary'].value_counts(normalize=True)}")

# Selecionar features importantes com base nas colunas disponíveis
features = [
    'age_at_list_registration', 'diabetes', 'Blood_type', 
    'underline_disease', 'prior_transplant', 'sex', 
    'cPRA', 'race', 'number_transfusion', 'time_on_Dialysis',
    'number_prior_transplant'
]

# Verificar se todas as features selecionadas existem no dataframe
available_features = [col for col in features if col in df.columns]
print(f"\nFeatures selecionadas após verificação: {available_features}")

# Verificar correlações entre as variáveis numéricas
numeric_features = df[available_features].select_dtypes(include=['int64', 'float64']).columns.tolist()
correlation = df[numeric_features].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Matriz de Correlação das Variáveis Numéricas')
plt.tight_layout()
plt.savefig('resultados_melhorados/matriz_correlacao.png')
plt.close()

# Função para preparar dados com tratamento avançado
def prepare_data_advanced(df, target_col, features):
    print(f"\nPreparando dados para predição de {target_col}...")
    
    # Remover linhas onde o alvo é nulo
    df_clean = df.dropna(subset=[target_col])
    
    # Separar features e target
    X = df_clean[features]
    y = df_clean[target_col]
    
    # Identificar colunas numéricas e categóricas
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    print(f"Features numéricas: {numeric_features}")
    print(f"Features categóricas: {categorical_features}")
    
    # Criar pipeline de pré-processamento avançado
    numeric_transformer = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # Dividir em treino e teste (70/30)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Aplicar pré-processamento
    print("Aplicando pré-processamento...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Obter nomes das colunas após one-hot encoding
    onehot_columns = []
    if categorical_features:
        encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
        for i, feature in enumerate(categorical_features):
            categories = encoder.categories_[i]
            for category in categories:
                onehot_columns.append(f"{feature}_{category}")
    
    all_feature_names = numeric_features + onehot_columns
    
    # Aplicar SMOTE para balancear as classes (apenas nos dados de treino)
    print("Aplicando SMOTE para balancear as classes...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_processed, y_train)
    
    print(f"Forma dos dados após pré-processamento:")
    print(f"X_train: {X_train_resampled.shape}")
    print(f"X_test: {X_test_processed.shape}")
    print(f"Distribuição de classes após SMOTE: {np.bincount(y_train_resampled)}")
    
    # Salvar dados processados
    data = {
        'X_train': X_train_resampled,
        'X_test': X_test_processed,
        'y_train': y_train_resampled,
        'y_test': y_test,
        'feature_names': all_feature_names,
        'preprocessor': preprocessor
    }
    
    return data

# Preparar dados para morte na fila
death_data = prepare_data_advanced(df, 'death_binary', available_features)

# Preparar dados para recebimento de transplante
transplant_data = prepare_data_advanced(df, 'transplant_binary', available_features)

# Salvar dados processados
print("\nSalvando dados processados...")
with open('resultados_melhorados/death_data_improved.pkl', 'wb') as f:
    pickle.dump(death_data, f)

with open('resultados_melhorados/transplant_data_improved.pkl', 'wb') as f:
    pickle.dump(transplant_data, f)

print("\nPré-processamento avançado concluído com sucesso!")
print("Os dados processados foram salvos em 'resultados_melhorados/'")

# Análise da importância das variáveis usando Random Forest
from sklearn.ensemble import RandomForestClassifier

print("\nAnalisando importância das variáveis...")

# Para morte na fila
rf_death = RandomForestClassifier(n_estimators=100, random_state=42)
rf_death.fit(death_data['X_train'], death_data['y_train'])

# Importância das variáveis
death_importances = rf_death.feature_importances_
death_indices = np.argsort(death_importances)[::-1]

plt.figure(figsize=(12, 8))
plt.title('Importância das Variáveis para Prever Morte na Fila')
plt.bar(range(len(death_indices[:15])), death_importances[death_indices[:15]], align='center')
plt.xticks(range(len(death_indices[:15])), [death_data['feature_names'][i] for i in death_indices[:15]], rotation=90)
plt.tight_layout()
plt.savefig('resultados_melhorados/importancia_variaveis_morte.png')
plt.close()

# Para recebimento de transplante
rf_transplant = RandomForestClassifier(n_estimators=100, random_state=42)
rf_transplant.fit(transplant_data['X_train'], transplant_data['y_train'])

# Importância das variáveis
transplant_importances = rf_transplant.feature_importances_
transplant_indices = np.argsort(transplant_importances)[::-1]

plt.figure(figsize=(12, 8))
plt.title('Importância das Variáveis para Prever Recebimento de Transplante')
plt.bar(range(len(transplant_indices[:15])), transplant_importances[transplant_indices[:15]], align='center')
plt.xticks(range(len(transplant_indices[:15])), [transplant_data['feature_names'][i] for i in transplant_indices[:15]], rotation=90)
plt.tight_layout()
plt.savefig('resultados_melhorados/importancia_variaveis_transplante.png')
plt.close()

# Análise da distribuição das classes
plt.figure(figsize=(10, 6))
class_counts = df['death_binary'].value_counts()
plt.bar(['Não (0)', 'Sim (1)'], class_counts.values)
plt.title('Distribuição da Variável Alvo: Morte na Fila')
plt.ylabel('Número de Pacientes')
plt.text(0, class_counts[0]/2, f"{class_counts[0]} ({class_counts[0]/sum(class_counts):.1%})", 
         ha='center', va='center', color='white', fontweight='bold')
plt.text(1, class_counts[1]/2, f"{class_counts[1]} ({class_counts[1]/sum(class_counts):.1%})", 
         ha='center', va='center', color='white', fontweight='bold')
plt.tight_layout()
plt.savefig('resultados_melhorados/distribuicao_morte.png')
plt.close()

plt.figure(figsize=(10, 6))
class_counts = df['transplant_binary'].value_counts()
plt.bar(['Não (0)', 'Sim (1)'], class_counts.values)
plt.title('Distribuição da Variável Alvo: Recebimento de Transplante')
plt.ylabel('Número de Pacientes')
plt.text(0, class_counts[0]/2, f"{class_counts[0]} ({class_counts[0]/sum(class_counts):.1%})", 
         ha='center', va='center', color='white', fontweight='bold')
plt.text(1, class_counts[1]/2, f"{class_counts[1]} ({class_counts[1]/sum(class_counts):.1%})", 
         ha='center', va='center', color='white', fontweight='bold')
plt.tight_layout()
plt.savefig('resultados_melhorados/distribuicao_transplante.png')
plt.close()

print("\nAnálise de importância das variáveis e distribuição das classes concluída!")
print("Gráficos salvos em 'resultados_melhorados/'")
