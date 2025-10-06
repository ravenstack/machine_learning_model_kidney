import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import os

# Criar diretório para salvar resultados
os.makedirs('resultados_melhorados/modelos', exist_ok=True)

# Carregar dados processados
print("Carregando dados processados...")
with open('resultados_melhorados/death_data_improved.pkl', 'rb') as f:
    death_data = pickle.load(f)

with open('resultados_melhorados/transplant_data_improved.pkl', 'rb') as f:
    transplant_data = pickle.load(f)

# Função para avaliar modelo
def evaluate_model(model, X_test, y_test, model_name, target_name):
    """Avalia o modelo e retorna métricas detalhadas."""
    y_pred = model.predict(X_test)
    y_pred_proba = None
    
    # Verificar se o modelo tem método predict_proba
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    else:
        # Para modelos sem predict_proba, usar decision_function se disponível
        if hasattr(model, "decision_function"):
            y_pred_proba = model.decision_function(X_test)
        else:
            y_pred_proba = y_pred  # Fallback para modelos sem scores
    
    # Calcular métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    # Calcular AUC apenas se temos probabilidades
    auc = 0
    if isinstance(y_pred_proba, np.ndarray):
        if len(np.unique(y_pred_proba)) > 1:  # Verificar se há variação nas probabilidades
            auc = roc_auc_score(y_test, y_pred_proba)
    
    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    
    # Relatório de classificação
    report = classification_report(y_test, y_pred, output_dict=True)
    
    # Criar visualização da matriz de confusão
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Não', 'Sim'], 
                yticklabels=['Não', 'Sim'])
    plt.title(f'Matriz de Confusão - {model_name} ({target_name})')
    plt.ylabel('Real')
    plt.xlabel('Previsto')
    plt.tight_layout()
    plt.savefig(f'resultados_melhorados/modelos/cm_{model_name}_{target_name}.png')
    plt.close()
    
    # Criar curva ROC se temos probabilidades
    if isinstance(y_pred_proba, np.ndarray) and len(np.unique(y_pred_proba)) > 1:
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'AUC = {auc:.4f}')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('Taxa de Falsos Positivos')
        plt.ylabel('Taxa de Verdadeiros Positivos')
        plt.title(f'Curva ROC - {model_name} ({target_name})')
        plt.legend(loc='lower right')
        plt.savefig(f'resultados_melhorados/modelos/roc_{model_name}_{target_name}.png')
        plt.close()
    
    # Retornar métricas
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'classification_report': report
    }
    
    return metrics

# Função para treinar e avaliar modelos com otimização de hiperparâmetros
def train_and_evaluate_models(data, target_name):
    """Treina e avalia múltiplos modelos com otimização de hiperparâmetros."""
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print(f"\n{'='*50}")
    print(f"Treinando modelos para: {target_name}")
    print(f"{'='*50}")
    
    # Definir modelos e hiperparâmetros para otimização
    models = {
        'KNN': {
            'model': KNeighborsClassifier(),
            'params': {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan']
            }
        },
        'DecisionTree': {
            'model': DecisionTreeClassifier(random_state=42),
            'params': {
                'max_depth': [3, 5, 7, 10, None],
                'min_samples_split': [2, 5, 10],
                'criterion': ['gini', 'entropy']
            }
        },
        'NaiveBayes': {
            'model': GaussianNB(),
            'params': {
                'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
            }
        },
        'LogisticRegression': {
            'model': LogisticRegression(random_state=42, max_iter=1000),
            'params': {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l2'],
                'solver': ['liblinear', 'saga'],
                'class_weight': [None, 'balanced']
            }
        },
        'RidgeClassifier': {
            'model': RidgeClassifier(random_state=42),
            'params': {
                'alpha': [0.01, 0.1, 1, 10, 100],
                'class_weight': [None, 'balanced']
            }
        },
        'RandomForest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 5, 10],
                'class_weight': [None, 'balanced']
            }
        },
        'GradientBoosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
        }
    }
    
    # Resultados para todos os modelos
    results = {}
    best_models = {}
    
    # Treinar e avaliar cada modelo
    for model_name, model_info in models.items():
        print(f"\nOtimizando hiperparâmetros para {model_name}...")
        
        # Configurar validação cruzada estratificada
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        # Otimizar hiperparâmetros
        grid_search = GridSearchCV(
            model_info['model'],
            model_info['params'],
            cv=cv,
            scoring='recall',  # Otimizar para recall
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Obter melhor modelo
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        
        print(f"Melhores hiperparâmetros para {model_name}: {best_params}")
        
        # Avaliar modelo
        metrics = evaluate_model(best_model, X_test, y_test, model_name, target_name)
        
        # Salvar resultados
        results[model_name] = {
            'best_params': best_params,
            'metrics': metrics
        }
        
        # Salvar modelo
        best_models[model_name] = best_model
        with open(f'resultados_melhorados/modelos/{model_name}_{target_name}.pkl', 'wb') as f:
            pickle.dump(best_model, f)
        
        # Imprimir métricas
        print(f"\nMétricas para {model_name}:")
        print(f"Acurácia: {metrics['accuracy']:.4f}")
        print(f"Precisão: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1']:.4f}")
        print(f"AUC: {metrics['auc']:.4f}")
    
    # Comparar modelos
    compare_models(results, target_name)
    
    return results, best_models

# Função para comparar modelos
def compare_models(results, target_name):
    """Compara os modelos e cria visualizações."""
    # Extrair métricas para comparação
    models = list(results.keys())
    accuracy = [results[model]['metrics']['accuracy'] for model in models]
    precision = [results[model]['metrics']['precision'] for model in models]
    recall = [results[model]['metrics']['recall'] for model in models]
    f1 = [results[model]['metrics']['f1'] for model in models]
    auc = [results[model]['metrics']['auc'] for model in models]
    
    # Criar DataFrame para visualização
    metrics_df = pd.DataFrame({
        'Modelo': models,
        'Acurácia': accuracy,
        'Precisão': precision,
        'Recall': recall,
        'F1-Score': f1,
        'AUC': auc
    })
    
    # Salvar métricas em CSV
    metrics_df.to_csv(f'resultados_melhorados/modelos/metricas_{target_name}.csv', index=False)
    
    # Criar visualização de barras para cada métrica
    metrics = ['Acurácia', 'Precisão', 'Recall', 'F1-Score', 'AUC']
    
    for metric in metrics:
        plt.figure(figsize=(12, 6))
        ax = sns.barplot(x='Modelo', y=metric, data=metrics_df)
        plt.title(f'Comparação de {metric} entre Modelos ({target_name})')
        plt.xticks(rotation=45)
        
        # Adicionar valores nas barras
        for i, v in enumerate(metrics_df[metric]):
            ax.text(i, v + 0.01, f'{v:.4f}', ha='center')
        
        plt.tight_layout()
        plt.savefig(f'resultados_melhorados/modelos/comparacao_{metric.lower()}_{target_name}.png')
        plt.close()
    
    # Criar gráfico de radar para comparação geral
    # Normalizar métricas para o gráfico de radar
    metrics_normalized = metrics_df.copy()
    for metric in metrics:
        max_val = metrics_df[metric].max()
        if max_val > 0:  # Evitar divisão por zero
            metrics_normalized[metric] = metrics_df[metric] / max_val
    
    # Configurar gráfico de radar
    categories = metrics
    N = len(categories)
    
    # Criar figura com subplots para cada modelo
    fig = plt.figure(figsize=(15, 10))
    
    for i, model in enumerate(models):
        values = metrics_normalized.loc[metrics_normalized['Modelo'] == model, metrics].values.flatten().tolist()
        values += values[:1]  # Fechar o polígono
        
        # Ângulos para cada eixo
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Fechar o polígono
        
        # Subplot
        ax = plt.subplot(2, 4, i+1, polar=True)
        
        # Desenhar polígono
        plt.plot(angles, values, linewidth=2, linestyle='solid')
        plt.fill(angles, values, alpha=0.25)
        
        # Adicionar rótulos
        plt.xticks(angles[:-1], categories, size=8)
        
        # Adicionar valores
        for angle, value, category in zip(angles[:-1], values[:-1], categories):
            original_value = metrics_df.loc[metrics_df['Modelo'] == model, category].values[0]
            ax.text(angle, value + 0.1, f'{original_value:.2f}', 
                    horizontalalignment='center', size=8)
        
        # Título do subplot
        plt.title(model, size=11, y=1.1)
    
    plt.tight_layout()
    plt.savefig(f'resultados_melhorados/modelos/radar_comparacao_{target_name}.png')
    plt.close()
    
    # Identificar melhor modelo com base no recall
    best_model_idx = recall.index(max(recall))
    best_model = models[best_model_idx]
    
    print(f"\nMelhor modelo para {target_name} (baseado no recall): {best_model}")
    print(f"Recall: {recall[best_model_idx]:.4f}")
    print(f"Acurácia: {accuracy[best_model_idx]:.4f}")
    print(f"Precisão: {precision[best_model_idx]:.4f}")
    print(f"F1-Score: {f1[best_model_idx]:.4f}")
    print(f"AUC: {auc[best_model_idx]:.4f}")
    
    # Salvar resumo do melhor modelo
    with open(f'resultados_melhorados/modelos/melhor_modelo_{target_name}.txt', 'w') as f:
        f.write(f"Melhor modelo para {target_name} (baseado no recall): {best_model}\n")
        f.write(f"Recall: {recall[best_model_idx]:.4f}\n")
        f.write(f"Acurácia: {accuracy[best_model_idx]:.4f}\n")
        f.write(f"Precisão: {precision[best_model_idx]:.4f}\n")
        f.write(f"F1-Score: {f1[best_model_idx]:.4f}\n")
        f.write(f"AUC: {auc[best_model_idx]:.4f}\n")
        f.write(f"\nMelhores hiperparâmetros: {results[best_model]['best_params']}\n")

# Treinar e avaliar modelos para morte na fila
death_results, death_models = train_and_evaluate_models(death_data, 'morte_na_fila')

# Treinar e avaliar modelos para recebimento de transplante
transplant_results, transplant_models = train_and_evaluate_models(transplant_data, 'recebimento_transplante')

print("\nTreinamento e avaliação de modelos concluídos!")
print("Resultados salvos em 'resultados_melhorados/modelos/'")
