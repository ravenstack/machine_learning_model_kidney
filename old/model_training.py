import pickle
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
import os

# Criar diretório para salvar os modelos
os.makedirs('modelos_treinados', exist_ok=True)

# Função para carregar dados
def load_data(filepath):
    print(f"Carregando dados de {filepath}...")
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data

# Função para treinar e avaliar modelos
def train_evaluate_models(data, task_name):
    print(f"\n--- Treinando modelos para: {task_name} ---")
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    # O preprocessador já foi aplicado, não precisamos dele aqui
    # preprocessor = data['preprocessor'] 
    feature_names = data['feature_names']

    models = {
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
        'RandomForest': RandomForestClassifier(random_state=42, class_weight='balanced'),
        'GradientBoosting': GradientBoostingClassifier(random_state=42)
    }

    # Definir grades de hiperparâmetros para GridSearchCV
    param_grids = {
        'LogisticRegression': {
            'C': [0.01, 0.1, 1, 10]
        },
        'RandomForest': {
            'n_estimators': [100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5]
        },
        'GradientBoosting': {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5]
        }
    }

    results = {}
    best_models = {}

    for model_name, model in models.items():
        print(f"\nTreinando {model_name}...")
        
        # Criar pipeline apenas com o modelo, pois os dados já estão pré-processados
        pipeline = Pipeline(steps=[(model_name.lower(), model)])
        
        # Ajustar os nomes dos parâmetros para o pipeline
        pipeline_param_grid = {f'{model_name.lower()}__{key}': value for key, value in param_grids[model_name].items()}

        # Usar GridSearchCV para encontrar os melhores hiperparâmetros
        grid_search = GridSearchCV(pipeline, pipeline_param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_score = grid_search.best_score_

        print(f"Melhores parâmetros para {model_name}: {best_params}")
        print(f"Melhor AUC (CV): {best_score:.4f}")

        # Avaliar no conjunto de teste
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]
        
        report = classification_report(y_test, y_pred)
        auc_test = roc_auc_score(y_test, y_proba)
        
        print(f"\nRelatório de Classificação ({model_name} - Teste):\n{report}")
        print(f"AUC ({model_name} - Teste): {auc_test:.4f}")

        results[model_name] = {
            'best_params': best_params,
            'best_score_cv': best_score,
            'classification_report_test': report,
            'auc_test': auc_test
        }
        best_models[model_name] = best_model

        # Salvar o melhor modelo treinado
        model_filename = f'/home/ubuntu/modelos_treinados/{task_name}_{model_name}_best.pkl'
        print(f"Salvando modelo em {model_filename}")
        with open(model_filename, 'wb') as f:
            pickle.dump(best_model, f)
            
    return results, best_models

# Carregar dados processados
death_data = load_data('/home/ubuntu/death_data.pkl')
transplant_data = load_data('/home/ubuntu/transplant_data.pkl')

# Treinar e avaliar modelos para previsão de morte
death_results, death_models = train_evaluate_models(death_data, 'death_prediction')

# Treinar e avaliar modelos para previsão de transplante
transplant_results, transplant_models = train_evaluate_models(transplant_data, 'transplant_prediction')

# Salvar resultados da avaliação
print("\nSalvando resultados da avaliação...")
with open('/home/ubuntu/modelos_treinados/evaluation_results.pkl', 'wb') as f:
    pickle.dump({'death_prediction': death_results, 'transplant_prediction': transplant_results}, f)

print("\nTreinamento e avaliação concluídos.")
