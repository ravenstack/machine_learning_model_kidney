import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
import os
from sklearn.preprocessing import OneHotEncoder

# Criar diretório para salvar as visualizações
os.makedirs('arvores_decisao', exist_ok=True)

# Função para carregar dados
def load_data(filepath):
    print(f"Carregando dados de {filepath}...")
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data

# Função para treinar e visualizar árvore de decisão
def train_visualize_decision_tree(data, task_name, max_depth=3):
    print(f"\n--- Treinando e visualizando árvore de decisão para: {task_name} ---")
    
    # Carregar dados originais para obter nomes de features corretos
    df = pd.read_csv('/home/ubuntu/upload/waitlist_kidney_brazil.csv', encoding='latin1')
    
    # Treinar uma nova árvore de decisão diretamente nos dados originais
    if task_name == 'morte_na_fila':
        # Preparar variável alvo
        df['death_binary'] = df['death'].map({'Sim': 1, 'Não': 0})
        
        # Selecionar features importantes
        features = [
            'age_at_list_registration', 'diabetes', 'Blood_type', 
            'underline_disease', 'prior_transplant', 'sex', 
            'cPRA', 'race', 'number_transfusion', 'time_on_Dialysis'
        ]
        
        # Remover linhas com valores ausentes
        df_clean = df[features + ['death_binary']].dropna()
        
        # Separar features e target
        X = df_clean[features]
        y = df_clean['death_binary']
        
    elif task_name == 'recebimento_transplante':
        # Preparar variável alvo
        df['transplant_binary'] = df['Transplant_Y_N'].map({'Sim': 1, 'Não': 0})
        
        # Selecionar features importantes
        features = [
            'age_at_list_registration', 'cPRA', 'Blood_type', 
            'prior_transplant', 'diabetes', 'underline_disease', 
            'number_prior_transplant', 'sex', 'race', 'time_on_Dialysis'
        ]
        
        # Remover linhas com valores ausentes
        df_clean = df[features + ['transplant_binary']].dropna()
        
        # Separar features e target
        X = df_clean[features]
        y = df_clean['transplant_binary']
    
    # Identificar colunas numéricas e categóricas
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    # Criar cópias para processamento
    X_numeric = X[numeric_features].copy()
    X_categorical = X[categorical_features].copy()
    
    # Preencher valores ausentes em colunas numéricas
    X_numeric = X_numeric.fillna(X_numeric.median())
    
    # Codificar variáveis categóricas usando OneHotEncoder
    if len(categorical_features) > 0:
        encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
        X_categorical_encoded = encoder.fit_transform(X_categorical)
        
        # Obter nomes das colunas codificadas
        encoded_feature_names = []
        for i, feature in enumerate(categorical_features):
            categories = encoder.categories_[i][1:]  # Ignorar a primeira categoria (drop='first')
            for category in categories:
                encoded_feature_names.append(f"{feature}_{category}")
        
        # Converter para DataFrame
        X_categorical_encoded_df = pd.DataFrame(
            X_categorical_encoded, 
            columns=encoded_feature_names,
            index=X.index
        )
        
        # Combinar features numéricas e categóricas
        X_processed = pd.concat([X_numeric, X_categorical_encoded_df], axis=1)
    else:
        X_processed = X_numeric
    
    # Obter lista final de nomes de features
    feature_names = X_processed.columns.tolist()
    
    # Dividir em treino e teste (70/30)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Treinar árvore de decisão com profundidade limitada para melhor visualização
    tree_model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    tree_model.fit(X_train, y_train)
    
    # Avaliar o modelo
    accuracy = tree_model.score(X_test, y_test)
    print(f"Acurácia da árvore de decisão (profundidade {max_depth}): {accuracy:.4f}")
    
    # Criar visualização da árvore
    plt.figure(figsize=(20, 10))
    plot_tree(tree_model, 
              feature_names=feature_names, 
              class_names=['Não', 'Sim'],
              filled=True, 
              rounded=True, 
              fontsize=10)
    plt.title(f'Árvore de Decisão para {task_name} (Profundidade {max_depth})')
    plt.tight_layout()
    plt.savefig(f'arvores_decisao/arvore_{task_name}_profundidade_{max_depth}.png', dpi=300)
    plt.close()
    
    # Criar uma versão mais simples para melhor visualização
    if max_depth > 2:
        simple_tree = DecisionTreeClassifier(max_depth=2, random_state=42)
        simple_tree.fit(X_train, y_train)
        
        plt.figure(figsize=(15, 8))
        plot_tree(simple_tree, 
                  feature_names=feature_names, 
                  class_names=['Não', 'Sim'],
                  filled=True, 
                  rounded=True, 
                  fontsize=12)
        plt.title(f'Árvore de Decisão Simplificada para {task_name} (Profundidade 2)')
        plt.tight_layout()
        plt.savefig(f'arvores_decisao/arvore_simplificada_{task_name}.png', dpi=300)
        plt.close()
    
    # Calcular e visualizar a importância das características
    importances = tree_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(12, 8))
    plt.title(f'Importância das Variáveis na Árvore de Decisão para {task_name}')
    plt.bar(range(len(indices)), importances[indices], align='center')
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=90)
    plt.tight_layout()
    plt.savefig(f'arvores_decisao/importancia_variaveis_{task_name}.png', dpi=300)
    plt.close()
    
    # Criar um arquivo de texto explicando a árvore
    with open(f'arvores_decisao/explicacao_{task_name}.md', 'w') as f:
        f.write(f"# Explicação da Árvore de Decisão para {task_name}\n\n")
        
        f.write("## Estrutura da Árvore\n\n")
        f.write("A árvore de decisão funciona dividindo os dados em subconjuntos com base em regras de decisão aplicadas às variáveis. ")
        f.write("Cada nó interno representa uma decisão baseada em uma variável, e cada folha representa uma previsão final.\n\n")
        
        f.write("## Variáveis Mais Importantes\n\n")
        f.write("As variáveis mais importantes para esta árvore de decisão são:\n\n")
        
        for i in range(min(5, len(indices))):
            idx = indices[i]
            f.write(f"{i+1}. **{feature_names[idx]}**: Importância relativa de {importances[idx]:.4f}\n")
        
        f.write("\n## Como Interpretar a Visualização\n\n")
        f.write("Na visualização da árvore:\n")
        f.write("- Cada nó mostra a condição de decisão, a impureza (gini), o número de amostras e a distribuição das classes\n")
        f.write("- Os nós em azul representam predominância da classe 'Não'\n")
        f.write("- Os nós em laranja representam predominância da classe 'Sim'\n")
        f.write("- A intensidade da cor indica a pureza do nó (quanto mais forte a cor, mais puras são as previsões)\n\n")
        
        f.write("## Exemplo de Interpretação\n\n")
        f.write("Para ilustrar como a árvore toma decisões, vamos seguir um caminho da raiz até uma folha:\n\n")
        
        # Obter algumas regras da árvore para exemplificar
        tree = tree_model.tree_
        feature = tree.feature
        threshold = tree.threshold
        
        # Exemplo do primeiro caminho (raiz até a primeira folha à esquerda)
        node = 0  # começar pela raiz
        path = []
        
        while feature[node] != -2:  # -2 indica um nó folha
            left_child = tree.children_left[node]
            right_child = tree.children_right[node]
            
            if feature[node] != -2:
                feat_name = feature_names[feature[node]]
                thresh = threshold[node]
                path.append((node, feat_name, thresh, left_child, right_child))
                node = left_child  # seguir pelo caminho da esquerda
            else:
                break
        
        # Escrever o caminho
        f.write("1. Começamos na raiz da árvore\n")
        for i, (node, feat, thresh, left, right) in enumerate(path):
            f.write(f"{i+2}. Verificamos se {feat} <= {thresh:.4f}\n")
            f.write(f"   - Se SIM: seguimos para o nó da esquerda (nó {left})\n")
            f.write(f"   - Se NÃO: seguimos para o nó da direita (nó {right})\n")
        
        f.write("\n## Limitações\n\n")
        f.write("É importante notar que esta árvore tem uma profundidade limitada para facilitar a visualização. ")
        f.write("Uma árvore mais profunda poderia capturar relações mais complexas, mas seria mais difícil de interpretar visualmente.\n\n")
        
        f.write("A acurácia desta árvore no conjunto de teste é de {:.2f}%.".format(accuracy * 100))
    
    return tree_model, feature_names, X_processed

# Treinar e visualizar árvores de decisão
death_tree, death_features, X_death = train_visualize_decision_tree(None, 'morte_na_fila', max_depth=3)
transplant_tree, transplant_features, X_transplant = train_visualize_decision_tree(None, 'recebimento_transplante', max_depth=3)

print("\nVisualização das árvores de decisão concluída com sucesso!")
print("As imagens e explicações foram salvas no diretório 'arvores_decisao'.")
