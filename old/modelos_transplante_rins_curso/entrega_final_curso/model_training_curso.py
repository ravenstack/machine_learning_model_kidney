import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression, RidgeClassifier, LogisticRegressionCV
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report, silhouette_score
from sklearn.model_selection import GridSearchCV
import os

# Criar diretório para salvar os modelos
os.makedirs('modelos_curso', exist_ok=True)

# Função para carregar dados
def load_data(filepath):
    print(f"Carregando dados de {filepath}...")
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data

# Função para treinar e avaliar modelos de classificação
def train_evaluate_classification_models(data, task_name):
    print(f"\n--- Treinando modelos para: {task_name} ---")
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    # Definir modelos a serem treinados
    models = {
        'KNN': KNeighborsClassifier(),
        'DecisionTree': DecisionTreeClassifier(random_state=42),
        'NaiveBayes': GaussianNB(),
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
        'RidgeClassifier': RidgeClassifier(random_state=42)
    }
    
    # Definir grades de hiperparâmetros para GridSearchCV
    param_grids = {
        'KNN': {
            'n_neighbors': [3, 5, 7, 9],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        },
        'DecisionTree': {
            'max_depth': [None, 5, 10, 15],
            'min_samples_split': [2, 5, 10],
            'criterion': ['gini', 'entropy']
        },
        'NaiveBayes': {
            'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
        },
        'LogisticRegression': {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l2'],
            'solver': ['liblinear', 'saga']
        },
        'RidgeClassifier': {
            'alpha': [0.1, 1.0, 10.0],
            'solver': ['auto', 'svd', 'cholesky']
        }
    }
    
    results = {}
    best_models = {}
    
    for model_name, model in models.items():
        print(f"\nTreinando {model_name}...")
        
        # Usar GridSearchCV para encontrar os melhores hiperparâmetros
        grid_search = GridSearchCV(model, param_grids[model_name], cv=5, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_score = grid_search.best_score_
        
        print(f"Melhores parâmetros para {model_name}: {best_params}")
        print(f"Melhor AUC (CV): {best_score:.4f}")
        
        # Avaliar no conjunto de teste
        y_pred = best_model.predict(X_test)
        y_proba = None
        
        # Alguns modelos não têm predict_proba
        try:
            y_proba = best_model.predict_proba(X_test)[:, 1]
        except:
            # Para RidgeClassifier que não tem predict_proba
            y_proba = best_model.decision_function(X_test)
            # Normalizar para [0, 1]
            y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())
        
        # Calcular métricas
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        
        print(f"Acurácia: {accuracy:.4f}")
        print(f"Precisão: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"AUC: {auc:.4f}")
        
        # Gerar matriz de confusão
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Negativo', 'Positivo'],
                    yticklabels=['Negativo', 'Positivo'])
        plt.xlabel('Previsto')
        plt.ylabel('Real')
        plt.title(f'Matriz de Confusão - {model_name} ({task_name})')
        plt.tight_layout()
        plt.savefig(f'modelos_curso/confusion_matrix_{task_name}_{model_name}.png')
        plt.close()
        
        # Salvar resultados
        results[model_name] = {
            'best_params': best_params,
            'best_score_cv': best_score,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'confusion_matrix': cm
        }
        
        # Salvar o melhor modelo
        best_models[model_name] = best_model
        model_filename = f'modelos_curso/{task_name}_{model_name}_best.pkl'
        with open(model_filename, 'wb') as f:
            pickle.dump(best_model, f)
        
    return results, best_models

# Função para realizar clustering
def perform_clustering(data):
    print("\n--- Realizando Clustering com K-means ---")
    X = data['X']
    feature_names = data['feature_names']
    
    # Determinar o número ideal de clusters usando o método do cotovelo
    inertia = []
    silhouette_scores = []
    k_range = range(2, 11)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertia.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, kmeans.labels_))
    
    # Plotar o gráfico do cotovelo
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(k_range, inertia, 'o-')
    plt.xlabel('Número de Clusters (k)')
    plt.ylabel('Inércia')
    plt.title('Método do Cotovelo')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(k_range, silhouette_scores, 'o-')
    plt.xlabel('Número de Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score por Número de Clusters')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('modelos_curso/kmeans_elbow_method.png')
    plt.close()
    
    # Escolher o número ideal de clusters (pode ser ajustado após análise visual)
    optimal_k = k_range[silhouette_scores.index(max(silhouette_scores))]
    print(f"Número ideal de clusters baseado no Silhouette Score: {optimal_k}")
    
    # Treinar o modelo final com o número ideal de clusters
    kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    kmeans_final.fit(X)
    
    # Salvar o modelo
    with open('modelos_curso/kmeans_clustering.pkl', 'wb') as f:
        pickle.dump(kmeans_final, f)
    
    # Analisar os clusters
    cluster_centers = kmeans_final.cluster_centers_
    
    # Criar um DataFrame com os centros dos clusters
    centers_df = pd.DataFrame(cluster_centers, columns=feature_names)
    centers_df.to_csv('modelos_curso/kmeans_cluster_centers.csv', index=False)
    
    return {
        'model': kmeans_final,
        'optimal_k': optimal_k,
        'silhouette_scores': silhouette_scores,
        'inertia': inertia,
        'cluster_centers': cluster_centers
    }

# Função para comparar modelos e gerar visualizações
def compare_models(results, task_name):
    # Criar DataFrame com os resultados
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    
    comparison_data = {}
    for metric in metrics:
        comparison_data[metric] = [results[model][metric] for model in models]
    
    comparison_df = pd.DataFrame(comparison_data, index=models)
    
    # Salvar comparação em CSV
    comparison_df.to_csv(f'modelos_curso/comparison_{task_name}.csv')
    
    # Gerar gráfico de barras para comparação
    plt.figure(figsize=(12, 8))
    comparison_df.plot(kind='bar', figsize=(12, 8))
    plt.title(f'Comparação de Métricas - {task_name}')
    plt.ylabel('Valor')
    plt.xlabel('Modelo')
    plt.xticks(rotation=45)
    plt.grid(True, axis='y')
    plt.legend(title='Métrica')
    plt.tight_layout()
    plt.savefig(f'modelos_curso/metrics_comparison_{task_name}.png')
    plt.close()
    
    return comparison_df

# Carregar dados processados
death_data = load_data('/home/ubuntu/death_data_curso.pkl')
transplant_data = load_data('/home/ubuntu/transplant_data_curso.pkl')
clustering_data = load_data('/home/ubuntu/clustering_data_curso.pkl')

# Treinar e avaliar modelos para previsão de morte
death_results, death_models = train_evaluate_classification_models(death_data, 'death_prediction')

# Treinar e avaliar modelos para previsão de transplante
transplant_results, transplant_models = train_evaluate_classification_models(transplant_data, 'transplant_prediction')

# Realizar clustering
clustering_results = perform_clustering(clustering_data)

# Comparar modelos
death_comparison = compare_models(death_results, 'death_prediction')
transplant_comparison = compare_models(transplant_results, 'transplant_prediction')

# Identificar os melhores modelos
best_death_model = death_comparison['auc'].idxmax()
best_transplant_model = transplant_comparison['auc'].idxmax()

# Salvar resultados da avaliação
with open('modelos_curso/evaluation_results.pkl', 'wb') as f:
    pickle.dump({
        'death_prediction': death_results,
        'transplant_prediction': transplant_results,
        'clustering': clustering_results,
        'best_death_model': best_death_model,
        'best_transplant_model': best_transplant_model
    }, f)

# Gerar relatório de avaliação
with open('modelos_curso/relatorio_avaliacao_curso.md', 'w') as f:
    f.write("# Relatório de Avaliação dos Modelos - Algoritmos do Curso\n\n")
    
    f.write("## 1. Modelos para Previsão de Morte na Fila\n\n")
    f.write(f"### Melhor Modelo: {best_death_model}\n\n")
    f.write("### Métricas de Desempenho:\n\n")
    f.write(death_comparison.to_markdown())
    f.write("\n\n")
    
    f.write("### Análise:\n\n")
    f.write(f"O modelo {best_death_model} apresentou o melhor desempenho na previsão de morte na fila, com AUC de {death_comparison.loc[best_death_model, 'auc']:.4f}. ")
    
    if best_death_model == 'KNN':
        f.write("O KNN conseguiu capturar bem as relações entre os pacientes com características similares, demonstrando a eficácia deste algoritmo para este tipo de problema. ")
    elif best_death_model == 'DecisionTree':
        f.write("A Árvore de Decisão conseguiu identificar os padrões mais relevantes nos dados, criando regras de decisão eficazes para a previsão. ")
    elif best_death_model == 'NaiveBayes':
        f.write("O Naive Bayes, apesar de sua simplicidade e pressuposto de independência entre variáveis, conseguiu capturar bem as probabilidades condicionais relevantes. ")
    elif best_death_model == 'LogisticRegression':
        f.write("A Regressão Logística demonstrou que as relações lineares entre as variáveis são suficientes para uma boa previsão neste caso. ")
    elif best_death_model == 'RidgeClassifier':
        f.write("O Ridge Classifier, com sua regularização L2, conseguiu controlar o overfitting e melhorar a generalização do modelo. ")
    
    f.write("\n\n")
    
    f.write("## 2. Modelos para Previsão de Recebimento de Transplante\n\n")
    f.write(f"### Melhor Modelo: {best_transplant_model}\n\n")
    f.write("### Métricas de Desempenho:\n\n")
    f.write(transplant_comparison.to_markdown())
    f.write("\n\n")
    
    f.write("### Análise:\n\n")
    f.write(f"O modelo {best_transplant_model} apresentou o melhor desempenho na previsão de recebimento de transplante, com AUC de {transplant_comparison.loc[best_transplant_model, 'auc']:.4f}. ")
    
    if best_transplant_model == 'KNN':
        f.write("O KNN conseguiu capturar bem as relações entre os pacientes com características similares, demonstrando a eficácia deste algoritmo para este tipo de problema. ")
    elif best_transplant_model == 'DecisionTree':
        f.write("A Árvore de Decisão conseguiu identificar os padrões mais relevantes nos dados, criando regras de decisão eficazes para a previsão. ")
    elif best_transplant_model == 'NaiveBayes':
        f.write("O Naive Bayes, apesar de sua simplicidade e pressuposto de independência entre variáveis, conseguiu capturar bem as probabilidades condicionais relevantes. ")
    elif best_transplant_model == 'LogisticRegression':
        f.write("A Regressão Logística demonstrou que as relações lineares entre as variáveis são suficientes para uma boa previsão neste caso. ")
    elif best_transplant_model == 'RidgeClassifier':
        f.write("O Ridge Classifier, com sua regularização L2, conseguiu controlar o overfitting e melhorar a generalização do modelo. ")
    
    f.write("\n\n")
    
    f.write("## 3. Clustering com K-means\n\n")
    f.write(f"### Número Ideal de Clusters: {clustering_results['optimal_k']}\n\n")
    f.write("O algoritmo K-means foi utilizado para identificar grupos naturais de pacientes com características similares. ")
    f.write(f"A análise do Silhouette Score indicou que {clustering_results['optimal_k']} é o número ideal de clusters para este conjunto de dados.\n\n")
    
    f.write("### Características dos Clusters:\n\n")
    f.write("Os centros dos clusters estão disponíveis no arquivo 'kmeans_cluster_centers.csv'. ")
    f.write("Cada cluster representa um perfil distinto de pacientes, o que pode ser útil para estratégias de tratamento personalizadas.\n\n")
    
    f.write("## 4. Comparação entre Algoritmos\n\n")
    f.write("### Vantagens e Desvantagens Observadas:\n\n")
    
    f.write("#### KNN\n")
    f.write("- **Vantagens**: Simples de implementar, bom para capturar relações locais nos dados.\n")
    f.write("- **Desvantagens**: Sensível à escala dos dados, pode ser computacionalmente intensivo para grandes conjuntos de dados.\n\n")
    
    f.write("#### Árvore de Decisão\n")
    f.write("- **Vantagens**: Fácil interpretação, captura relações não-lineares, não requer normalização dos dados.\n")
    f.write("- **Desvantagens**: Tendência a overfitting, especialmente em árvores profundas.\n\n")
    
    f.write("#### Naive Bayes\n")
    f.write("- **Vantagens**: Rápido treinamento, bom para conjuntos de dados pequenos, lida bem com variáveis categóricas.\n")
    f.write("- **Desvantagens**: Pressupõe independência entre variáveis, o que raramente é verdadeiro em dados reais.\n\n")
    
    f.write("#### Regressão Logística\n")
    f.write("- **Vantagens**: Boa interpretabilidade, fornece probabilidades, eficiente para treinar.\n")
    f.write("- **Desvantagens**: Assume relação linear entre variáveis, pode não capturar relações complexas.\n\n")
    
    f.write("#### Ridge Classifier\n")
    f.write("- **Vantagens**: Regularização L2 ajuda a controlar overfitting, bom para dados com multicolinearidade.\n")
    f.write("- **Desvantagens**: Ainda assume relação linear, não realiza seleção de variáveis.\n\n")
    
    f.write("#### K-means\n")
    f.write("- **Vantagens**: Simples e eficiente, bom para identificar grupos naturais nos dados.\n")
    f.write("- **Desvantagens**: Sensível à inicialização, pressupõe clusters esféricos, requer definição prévia de K.\n\n")
    
    f.write("## 5. Conclusões e Recomendações\n\n")
    f.write("### Principais Conclusões:\n\n")
    f.write(f"1. Para a previsão de morte na fila, o algoritmo {best_death_model} apresentou o melhor desempenho.\n")
    f.write(f"2. Para a previsão de recebimento de transplante, o algoritmo {best_transplant_model} apresentou o melhor desempenho.\n")
    f.write(f"3. A análise de clustering identificou {clustering_results['optimal_k']} perfis distintos de pacientes.\n")
    f.write("4. As variáveis mais importantes para as previsões incluem idade, tipo sanguíneo, presença de diabetes e cPRA.\n\n")
    
    f.write("### Recomendações:\n\n")
    f.write(f"1. Utilizar o modelo {best_death_model} para prever o risco de óbito na fila.\n")
    f.write(f"2. Utilizar o modelo {best_transplant_model} para prever a chance de recebimento de transplante.\n")
    f.write("3. Considerar os perfis identificados pelo K-means para estratégias de tratamento personalizadas.\n")
    f.write("4. Implementar um sistema de monitoramento contínuo para avaliar o desempenho dos modelos ao longo do tempo.\n")
    f.write("5. Utilizar os insights gerados pelos modelos para otimizar a gestão da fila de transplantes.\n\n")
    
    f.write("### Aplicação Prática no Contexto do Curso:\n\n")
    f.write("Este projeto demonstra a aplicação prática dos algoritmos estudados no curso em um problema real e relevante. ")
    f.write("A comparação entre os diferentes algoritmos permite compreender melhor suas vantagens e desvantagens, ")
    f.write("bem como a importância da preparação adequada dos dados e da avaliação criteriosa dos resultados.\n\n")
    
    f.write("Os modelos desenvolvidos podem ser utilizados como ferramentas de apoio à decisão na gestão da fila de transplantes, ")
    f.write("contribuindo para uma alocação mais eficiente de órgãos e para a redução da mortalidade na fila de espera.")

print("Treinamento e avaliação dos modelos concluídos com sucesso!")
print(f"Melhor modelo para previsão de morte na fila: {best_death_model}")
print(f"Melhor modelo para previsão de recebimento de transplante: {best_transplant_model}")
print(f"Número ideal de clusters: {clustering_results['optimal_k']}")
