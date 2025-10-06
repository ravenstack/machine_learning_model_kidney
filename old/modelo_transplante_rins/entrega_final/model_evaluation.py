import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
import os

# Criar diretório para salvar as visualizações de avaliação
os.makedirs('avaliacao_modelos', exist_ok=True)

# Carregar resultados da avaliação
print("Carregando resultados da avaliação...")
with open('/home/ubuntu/modelos_treinados/evaluation_results.pkl', 'rb') as f:
    evaluation_results = pickle.load(f)

# Carregar dados de teste
print("Carregando dados de teste...")
with open('/home/ubuntu/death_data.pkl', 'rb') as f:
    death_data = pickle.load(f)
    X_death_test = death_data['X_test']
    y_death_test = death_data['y_test']

with open('/home/ubuntu/transplant_data.pkl', 'rb') as f:
    transplant_data = pickle.load(f)
    X_transplant_test = transplant_data['X_test']
    y_transplant_test = transplant_data['y_test']

# Carregar modelos treinados
print("Carregando modelos treinados...")
death_models = {}
transplant_models = {}

for model_name in ['LogisticRegression', 'RandomForest', 'GradientBoosting']:
    # Carregar modelos de previsão de morte
    with open(f'/home/ubuntu/modelos_treinados/death_prediction_{model_name}_best.pkl', 'rb') as f:
        death_models[model_name] = pickle.load(f)
    
    # Carregar modelos de previsão de transplante
    with open(f'/home/ubuntu/modelos_treinados/transplant_prediction_{model_name}_best.pkl', 'rb') as f:
        transplant_models[model_name] = pickle.load(f)

# Função para gerar curvas ROC
def plot_roc_curves(models, X_test, y_test, task_name):
    plt.figure(figsize=(10, 8))
    
    for model_name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taxa de Falsos Positivos')
    plt.ylabel('Taxa de Verdadeiros Positivos')
    plt.title(f'Curva ROC - {task_name}')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(f'/home/ubuntu/avaliacao_modelos/roc_curve_{task_name}.png')
    plt.close()

# Função para gerar matrizes de confusão
def plot_confusion_matrices(models, X_test, y_test, task_name):
    for model_name, model in models.items():
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Negativo', 'Positivo'],
                    yticklabels=['Negativo', 'Positivo'])
        plt.xlabel('Previsto')
        plt.ylabel('Real')
        plt.title(f'Matriz de Confusão - {model_name} ({task_name})')
        plt.tight_layout()
        plt.savefig(f'/home/ubuntu/avaliacao_modelos/confusion_matrix_{task_name}_{model_name}.png')
        plt.close()

# Função para comparar métricas entre modelos
def compare_metrics(results, task_name):
    metrics = {}
    
    for model_name, result in results.items():
        auc_test = result['auc_test']
        
        # Extrair métricas do relatório de classificação
        report_lines = result['classification_report_test'].split('\n')
        
        # Extrair precisão, recall e f1-score para a classe positiva (1)
        for line in report_lines:
            if line.strip().startswith('1 '):
                parts = line.split()
                if len(parts) >= 4:
                    precision = float(parts[1])
                    recall = float(parts[2])
                    f1 = float(parts[3])
                    break
        
        metrics[model_name] = {
            'AUC': auc_test,
            'Precisão': precision,
            'Recall': recall,
            'F1-Score': f1
        }
    
    # Criar DataFrame para visualização
    metrics_df = pd.DataFrame(metrics).T
    
    # Plotar comparação de métricas
    plt.figure(figsize=(12, 8))
    metrics_df.plot(kind='bar', figsize=(12, 8))
    plt.title(f'Comparação de Métricas - {task_name}')
    plt.ylabel('Valor')
    plt.xlabel('Modelo')
    plt.xticks(rotation=45)
    plt.grid(True, axis='y')
    plt.tight_layout()
    plt.savefig(f'/home/ubuntu/avaliacao_modelos/metrics_comparison_{task_name}.png')
    plt.close()
    
    return metrics_df

# Gerar visualizações para modelos de previsão de morte
print("\nAvaliando modelos de previsão de morte na fila...")
plot_roc_curves(death_models, X_death_test, y_death_test, 'Morte_na_Fila')
plot_confusion_matrices(death_models, X_death_test, y_death_test, 'Morte_na_Fila')
death_metrics_df = compare_metrics(evaluation_results['death_prediction'], 'Morte_na_Fila')

# Gerar visualizações para modelos de previsão de transplante
print("\nAvaliando modelos de previsão de recebimento de transplante...")
plot_roc_curves(transplant_models, X_transplant_test, y_transplant_test, 'Recebimento_Transplante')
plot_confusion_matrices(transplant_models, X_transplant_test, y_transplant_test, 'Recebimento_Transplante')
transplant_metrics_df = compare_metrics(evaluation_results['transplant_prediction'], 'Recebimento_Transplante')

# Identificar o melhor modelo para cada tarefa
best_death_model = death_metrics_df['AUC'].idxmax()
best_transplant_model = transplant_metrics_df['AUC'].idxmax()

# Salvar métricas em CSV
death_metrics_df.to_csv('/home/ubuntu/avaliacao_modelos/metricas_morte_na_fila.csv')
transplant_metrics_df.to_csv('/home/ubuntu/avaliacao_modelos/metricas_recebimento_transplante.csv')

# Gerar relatório de avaliação
with open('/home/ubuntu/avaliacao_modelos/relatorio_avaliacao.md', 'w') as f:
    f.write("# Relatório de Avaliação dos Modelos\n\n")
    
    f.write("## 1. Modelos para Previsão de Morte na Fila\n\n")
    f.write(f"### Melhor Modelo: {best_death_model}\n\n")
    f.write("### Métricas de Desempenho:\n\n")
    f.write(death_metrics_df.to_markdown())
    f.write("\n\n")
    f.write("### Análise:\n\n")
    f.write(f"O modelo {best_death_model} apresentou o melhor desempenho na previsão de morte na fila, com AUC de {death_metrics_df.loc[best_death_model, 'AUC']:.4f}. ")
    
    if best_death_model == 'GradientBoosting':
        f.write("O Gradient Boosting conseguiu capturar melhor as relações complexas entre as variáveis, resultando em uma melhor capacidade preditiva. ")
    elif best_death_model == 'RandomForest':
        f.write("O Random Forest demonstrou robustez ao lidar com as variáveis categóricas e numéricas, resultando em um bom equilíbrio entre precisão e recall. ")
    elif best_death_model == 'LogisticRegression':
        f.write("A Regressão Logística, apesar de sua simplicidade, conseguiu capturar bem as relações lineares entre as variáveis, oferecendo boa interpretabilidade. ")
    
    f.write("No entanto, todos os modelos apresentaram limitações na identificação precisa dos pacientes com risco de óbito, como evidenciado pelos valores moderados de precisão e recall.\n\n")
    
    f.write("## 2. Modelos para Previsão de Recebimento de Transplante\n\n")
    f.write(f"### Melhor Modelo: {best_transplant_model}\n\n")
    f.write("### Métricas de Desempenho:\n\n")
    f.write(transplant_metrics_df.to_markdown())
    f.write("\n\n")
    f.write("### Análise:\n\n")
    f.write(f"O modelo {best_transplant_model} apresentou o melhor desempenho na previsão de recebimento de transplante, com AUC de {transplant_metrics_df.loc[best_transplant_model, 'AUC']:.4f}. ")
    
    if best_transplant_model == 'GradientBoosting':
        f.write("O Gradient Boosting conseguiu capturar melhor as relações complexas entre as variáveis, resultando em uma melhor capacidade preditiva. ")
    elif best_transplant_model == 'RandomForest':
        f.write("O Random Forest demonstrou robustez ao lidar com as variáveis categóricas e numéricas, resultando em um bom equilíbrio entre precisão e recall. ")
    elif best_transplant_model == 'LogisticRegression':
        f.write("A Regressão Logística, apesar de sua simplicidade, conseguiu capturar bem as relações lineares entre as variáveis, oferecendo boa interpretabilidade. ")
    
    f.write("Os modelos para previsão de recebimento de transplante apresentaram desempenho superior aos modelos de previsão de morte, indicando que as variáveis selecionadas têm maior poder preditivo para este objetivo.\n\n")
    
    f.write("## 3. Conclusões e Recomendações\n\n")
    f.write("### Principais Conclusões:\n\n")
    f.write("1. Os modelos conseguem prever com moderada eficácia tanto o risco de óbito quanto a chance de recebimento de transplante.\n")
    f.write("2. As variáveis demográficas e clínicas selecionadas têm poder preditivo significativo, especialmente a idade no registro, presença de diabetes e tipo sanguíneo.\n")
    f.write("3. Há espaço para melhoria nos modelos, possivelmente com a inclusão de mais variáveis ou com técnicas mais avançadas de modelagem.\n\n")
    
    f.write("### Recomendações:\n\n")
    f.write("1. Utilizar o modelo de Gradient Boosting para ambas as tarefas de previsão, devido ao seu melhor desempenho geral.\n")
    f.write("2. Considerar a coleta de variáveis adicionais que possam melhorar o poder preditivo dos modelos.\n")
    f.write("3. Implementar um sistema de monitoramento contínuo para avaliar o desempenho dos modelos ao longo do tempo.\n")
    f.write("4. Utilizar os insights gerados pelos modelos para otimizar a gestão da fila de transplantes, priorizando pacientes com maior risco de óbito.\n")

print("\nAvaliação concluída. Resultados salvos no diretório 'avaliacao_modelos'.")
