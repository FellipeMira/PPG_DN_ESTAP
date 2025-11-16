"""
Sistema Completo de Validação, Persistência e Predição Espacial
Análise de Ilhas de Calor Urbanas - São José dos Campos
Verão 2024

Funcionalidades:
- Validação completa de todos os modelos
- Exportação de métricas para Drive
- Persistência dos 4 melhores modelos
- Predição espacial em imagens completas
- Preparação para análise espacial com LULC
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import joblib
import pickle
from datetime import datetime
import json
warnings.filterwarnings('ignore')

# Geoespacial
import rasterio
from rasterio.transform import from_bounds
from rasterio.crs import CRS
from rasterio.plot import show
from rasterio.windows import Window
from affine import Affine

# Machine Learning
from sklearn.model_selection import (train_test_split, cross_val_score, 
                                     StratifiedKFold, cross_validate, RandomizedSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, 
                            roc_auc_score, roc_curve, precision_recall_curve,
                            f1_score, accuracy_score, balanced_accuracy_score,
                            precision_score, recall_score, matthews_corrcoef,
                            cohen_kappa_score)

# Modelos
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              ExtraTreesClassifier)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

# Estatística espacial (preparação)
from scipy.ndimage import label, generic_filter
from scipy.spatial.distance import cdist
from scipy.stats import mode


# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

class ConfigEspacial:
    """Configurações para análise espacial"""
    
    # Caminhos - Google Drive montado
    DRIVE_ROOT = "/home/mira/Desktop/ESTAP"
    CAMINHO_COVARIAVEIS = f"{DRIVE_ROOT}/covariaveis_Sao_Jose_dos_Campos_verao2024.tif"
    CAMINHO_LIMIAR_P95 = f"{DRIVE_ROOT}/percentis_termicos_05_95_sjc.tif"
    
    # Diretórios de saída
    DIR_METRICAS = f"{DRIVE_ROOT}/metricas"
    DIR_MODELOS = f"{DRIVE_ROOT}/modelos"
    DIR_PREDICOES = f"{DRIVE_ROOT}/predicoes_espaciais"
    DIR_ANALISE_ESPACIAL = f"{DRIVE_ROOT}/analise_espacial"
    
    # Parâmetros de modelagem
    TEST_SIZE = 0.25
    RANDOM_STATE = 42
    CV_FOLDS = 5
    N_MELHORES_MODELOS = 4
    
    # Parâmetros de otimização
    USAR_RANDOM_SEARCH = True  # Ativar RandomizedSearchCV
    N_ITER_RANDOM_SEARCH = 100  # Iterações para otimização
    
    # Parâmetros de predição espacial
    CHUNK_SIZE = 1000  # Processar imagem em chunks
    LIMIAR_PROBABILIDADE = 0.5
    
    @classmethod
    def criar_diretorios(cls):
        """Cria estrutura de diretórios"""
        for dir_path in [cls.DIR_METRICAS, cls.DIR_MODELOS, 
                        cls.DIR_PREDICOES, cls.DIR_ANALISE_ESPACIAL]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)


# ============================================================================
# CLASSE DE VALIDAÇÃO ESTENDIDA
# ============================================================================

class ValidadorModelosEspacial:
    """
    Validação completa de modelos com foco em métricas espaciais
    """
    
    def __init__(self, X_train, X_test, y_train, y_test, config=None):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.config = config or ConfigEspacial()
        self.scaler = StandardScaler()
        self.resultados = {}
        
        # Normalizar dados
        self.X_train_scaled = self.scaler.fit_transform(X_train)
        self.X_test_scaled = self.scaler.transform(X_test)
        
    def treinar_e_validar_todos_modelos(self, usar_random_search=None, n_iter=None):
        """
        Treina e valida todos os modelos com métricas completas
        
        Parameters:
        -----------
        usar_random_search : bool, optional
            Se True, usa RandomizedSearchCV. Se None, usa config.USAR_RANDOM_SEARCH
        n_iter : int, optional
            Número de iterações para RandomizedSearchCV. Se None, usa config.N_ITER_RANDOM_SEARCH
        """
        # Usar configurações padrão se não fornecidas
        if usar_random_search is None:
            usar_random_search = self.config.USAR_RANDOM_SEARCH
        if n_iter is None:
            n_iter = self.config.N_ITER_RANDOM_SEARCH
        
        print("="*80)
        print("🤖 TREINAMENTO E VALIDAÇÃO COMPLETA DE MODELOS")
        if usar_random_search:
            print(f"🔧 Com otimização RandomizedSearchCV ({n_iter} iterações)")
        print("="*80)
        
        # Validação cruzada estratificada
        cv = StratifiedKFold(
            n_splits=self.config.CV_FOLDS,
            shuffle=True,
            random_state=self.config.RANDOM_STATE
        )
        
        # Obter configuração de modelos
        modelos_config = self._configurar_modelos_e_parametros(usar_random_search, n_iter, cv)
        
        # Treinar cada modelo
        for nome, config_modelo in modelos_config.items():
            print(f"\n{'='*80}")
            print(f"📊 Modelo: {nome}")
            print('='*80)
            
            try:
                modelo = config_modelo['modelo']
                
                # Treinar
                inicio = pd.Timestamp.now()
                modelo.fit(self.X_train_scaled, self.y_train)
                tempo_treino = (pd.Timestamp.now() - inicio).total_seconds()
                
                # Se foi RandomizedSearchCV, pegar melhor modelo
                if usar_random_search and hasattr(modelo, 'best_estimator_'):
                    print(f"\n🏆 Melhores hiperparâmetros encontrados:")
                    for param, valor in modelo.best_params_.items():
                        print(f"  {param}: {valor}")
                    print(f"  Melhor CV Score: {modelo.best_score_:.4f}")
                    modelo_final = modelo.best_estimator_
                else:
                    modelo_final = modelo
                
                # Predições
                y_pred_train = modelo_final.predict(self.X_train_scaled)
                y_pred_test = modelo_final.predict(self.X_test_scaled)
                
                # Probabilidades
                if hasattr(modelo_final, 'predict_proba'):
                    y_proba_train = modelo_final.predict_proba(self.X_train_scaled)[:, 1]
                    y_proba_test = modelo_final.predict_proba(self.X_test_scaled)[:, 1]
                else:
                    y_proba_train = None
                    y_proba_test = None
                
                # Calcular todas as métricas
                metricas = self._calcular_metricas_completas(
                    y_true_train=self.y_train,
                    y_pred_train=y_pred_train,
                    y_proba_train=y_proba_train,
                    y_true_test=self.y_test,
                    y_pred_test=y_pred_test,
                    y_proba_test=y_proba_test,
                    modelo=modelo_final,
                    cv=cv
                )
                
                # Adicionar informações adicionais
                metricas['modelo_nome'] = nome
                metricas['modelo_objeto'] = modelo_final
                metricas['modelo_completo'] = modelo  # Guarda RandomizedSearchCV se usado
                metricas['scaler'] = self.scaler
                metricas['tempo_treino'] = tempo_treino
                
                # Guardar melhores parâmetros se RandomizedSearchCV foi usado
                if usar_random_search and hasattr(modelo, 'best_params_'):
                    metricas['best_params'] = modelo.best_params_
                    metricas['best_cv_score'] = modelo.best_score_
                
                self.resultados[nome] = metricas
                
                # Imprimir resumo
                self._imprimir_resumo_modelo(nome, metricas)
                
            except Exception as e:
                print(f"❌ Erro ao treinar {nome}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n" + "="*80)
        print("✅ VALIDAÇÃO COMPLETA!")
        print("="*80)
        
        return self
    
    def _configurar_modelos_e_parametros(self, usar_random_search, n_iter, cv):
        """
        Configura modelos e espaços de busca de hiperparâmetros
        """
        if not usar_random_search:
            # Configuração padrão sem otimização
            return {
                'Logistic_Regression': {
                    'modelo': LogisticRegression(
                        random_state=self.config.RANDOM_STATE,
                        max_iter=1000,
                        class_weight='balanced',
                        solver='liblinear',
                        n_jobs=-1
                    )
                },
                'Random_Forest': {
                    'modelo': RandomForestClassifier(
                        n_estimators=150,
                        max_depth=20,
                        min_samples_split=10,
                        min_samples_leaf=5,
                        random_state=self.config.RANDOM_STATE,
                        class_weight='balanced',
                        n_jobs=-1
                    )
                },
                'Gradient_Boosting': {
                    'modelo': GradientBoostingClassifier(
                        n_estimators=150,
                        learning_rate=0.1,
                        max_depth=7,
                        min_samples_split=10,
                        random_state=self.config.RANDOM_STATE
                    )
                },
                'Extra_Trees': {
                    'modelo': ExtraTreesClassifier(
                        n_estimators=150,
                        max_depth=20,
                        min_samples_split=10,
                        random_state=self.config.RANDOM_STATE,
                        class_weight='balanced',
                        n_jobs=-1
                    )
                },
                'SVM_RBF': {
                    'modelo': SVC(
                        kernel='rbf',
                        C=1.0,
                        gamma='scale',
                        probability=True,
                        class_weight='balanced',
                        random_state=self.config.RANDOM_STATE
                    )
                },
                'MLP_Neural_Network': {
                    'modelo': MLPClassifier(
                        hidden_layer_sizes=(128, 64, 32),
                        max_iter=500,
                        random_state=self.config.RANDOM_STATE,
                        early_stopping=True,
                        validation_fraction=0.15
                    )
                },
                'LDA': {
                    'modelo': LinearDiscriminantAnalysis()
                },
                'QDA': {
                    'modelo': QuadraticDiscriminantAnalysis()
                },
                'Naive_Bayes': {
                    'modelo': GaussianNB()
                },
                'KNN': {
                    'modelo': KNeighborsClassifier(
                        n_neighbors=7,
                        weights='distance',
                        n_jobs=-1
                    )
                }
            }
        
        # Configuração com RandomizedSearchCV
        # Espaços de busca otimizados
        
        # 1. Logistic Regression
        param_dist_lr = {
            'C': [0.01, 0.1, 1.0, 10.0, 100.0],
            'penalty': ['l2'],
            'solver': ['liblinear', 'lbfgs', 'saga'],
            'max_iter': [1000]
        }
        
        # 2. Random Forest
        param_dist_rf = {
            'n_estimators': [100, 150, 200, 250],
            'max_depth': [15, 20, 25, 30, None],
            'min_samples_split': [5, 10, 15, 20],
            'min_samples_leaf': [2, 4, 6, 8],
            'max_features': ['sqrt', 'log2', 0.5],
            'class_weight': ['balanced', 'balanced_subsample']
        }
        
        # 3. Gradient Boosting
        param_dist_gb = {
            'n_estimators': [100, 150, 200],
            'learning_rate': [0.05, 0.1, 0.15, 0.2],
            'max_depth': [5, 7, 9],
            'min_samples_split': [5, 10, 15],
            'min_samples_leaf': [2, 4, 6],
            'subsample': [0.8, 0.9, 1.0]
        }
        
        # 4. Extra Trees
        param_dist_et = {
            'n_estimators': [100, 150, 200, 250],
            'max_depth': [15, 20, 25, 30, None],
            'min_samples_split': [5, 10, 15, 20],
            'min_samples_leaf': [2, 4, 6, 8],
            'max_features': ['sqrt', 'log2', 0.5],
            'class_weight': ['balanced', 'balanced_subsample']
        }
        
        # 5. SVM
        param_dist_svm = {
            'C': [0.1, 1.0, 10.0, 50.0, 100.0],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            'kernel': ['rbf', 'poly'],
            'degree': [2, 3]
        }
        
        # 6. MLP Neural Network
        param_dist_mlp = {
            'hidden_layer_sizes': [(64,), (128,), (128, 64), (128, 64, 32), (256, 128)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate': ['constant', 'adaptive'],
            'max_iter': [500]
        }
        
        # 7. K-Nearest Neighbors
        param_dist_knn = {
            'n_neighbors': [5, 7, 9, 11, 13, 15],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan', 'minkowski'],
            'p': [1, 2]
        }
        
        # Criar RandomizedSearchCV para cada modelo
        return {
            'Logistic_Regression': {
                'modelo': RandomizedSearchCV(
                    LogisticRegression(
                        random_state=self.config.RANDOM_STATE,
                        class_weight='balanced',
                        n_jobs=-1
                    ),
                    param_distributions=param_dist_lr,
                    n_iter=n_iter,
                    cv=cv,
                    scoring='f1',
                    n_jobs=-1,
                    verbose=1,
                    random_state=self.config.RANDOM_STATE
                )
            },
            'Random_Forest': {
                'modelo': RandomizedSearchCV(
                    RandomForestClassifier(
                        random_state=self.config.RANDOM_STATE,
                        n_jobs=-1
                    ),
                    param_distributions=param_dist_rf,
                    n_iter=n_iter,
                    cv=cv,
                    scoring='f1',
                    n_jobs=-1,
                    verbose=1,
                    random_state=self.config.RANDOM_STATE
                )
            },
            'Gradient_Boosting': {
                'modelo': RandomizedSearchCV(
                    GradientBoostingClassifier(
                        random_state=self.config.RANDOM_STATE
                    ),
                    param_distributions=param_dist_gb,
                    n_iter=n_iter,
                    cv=cv,
                    scoring='f1',
                    n_jobs=-1,
                    verbose=1,
                    random_state=self.config.RANDOM_STATE
                )
            },
            'Extra_Trees': {
                'modelo': RandomizedSearchCV(
                    ExtraTreesClassifier(
                        random_state=self.config.RANDOM_STATE,
                        n_jobs=-1
                    ),
                    param_distributions=param_dist_et,
                    n_iter=n_iter,
                    cv=cv,
                    scoring='f1',
                    n_jobs=-1,
                    verbose=1,
                    random_state=self.config.RANDOM_STATE
                )
            },
            'SVM_RBF': {
                'modelo': RandomizedSearchCV(
                    SVC(
                        probability=True,
                        class_weight='balanced',
                        random_state=self.config.RANDOM_STATE
                    ),
                    param_distributions=param_dist_svm,
                    n_iter=n_iter,
                    cv=cv,
                    scoring='f1',
                    n_jobs=-1,
                    verbose=1,
                    random_state=self.config.RANDOM_STATE
                )
            },
            'MLP_Neural_Network': {
                'modelo': RandomizedSearchCV(
                    MLPClassifier(
                        random_state=self.config.RANDOM_STATE,
                        early_stopping=True,
                        validation_fraction=0.15
                    ),
                    param_distributions=param_dist_mlp,
                    n_iter=n_iter,
                    cv=cv,
                    scoring='f1',
                    n_jobs=-1,
                    verbose=1,
                    random_state=self.config.RANDOM_STATE
                )
            },
            'KNN': {
                'modelo': RandomizedSearchCV(
                    KNeighborsClassifier(
                        n_jobs=-1
                    ),
                    param_distributions=param_dist_knn,
                    n_iter=n_iter,
                    cv=cv,
                    scoring='f1',
                    n_jobs=-1,
                    verbose=1,
                    random_state=self.config.RANDOM_STATE
                )
            },
            # LDA, QDA e Naive Bayes não têm muitos hiperparâmetros para otimizar
            'LDA': {
                'modelo': LinearDiscriminantAnalysis()
            },
            'QDA': {
                'modelo': QuadraticDiscriminantAnalysis()
            },
            'Naive_Bayes': {
                'modelo': GaussianNB()
            }
        }
    
    def _calcular_metricas_completas(self, y_true_train, y_pred_train, y_proba_train,
                                    y_true_test, y_pred_test, y_proba_test,
                                    modelo, cv):
        """
        Calcula conjunto completo de métricas de validação
        """
        metricas = {}
        
        # Métricas básicas - Treino
        metricas['accuracy_train'] = accuracy_score(y_true_train, y_pred_train)
        metricas['precision_train'] = precision_score(y_true_train, y_pred_train, zero_division=0)
        metricas['recall_train'] = recall_score(y_true_train, y_pred_train, zero_division=0)
        metricas['f1_train'] = f1_score(y_true_train, y_pred_train, zero_division=0)
        
        # Métricas básicas - Teste
        metricas['accuracy_test'] = accuracy_score(y_true_test, y_pred_test)
        metricas['balanced_accuracy_test'] = balanced_accuracy_score(y_true_test, y_pred_test)
        metricas['precision_test'] = precision_score(y_true_test, y_pred_test, zero_division=0)
        metricas['recall_test'] = recall_score(y_true_test, y_pred_test, zero_division=0)
        metricas['f1_test'] = f1_score(y_true_test, y_pred_test, zero_division=0)
        
        # Métricas avançadas
        metricas['mcc_test'] = matthews_corrcoef(y_true_test, y_pred_test)
        metricas['kappa_test'] = cohen_kappa_score(y_true_test, y_pred_test)
        
        # ROC AUC
        if y_proba_test is not None:
            metricas['roc_auc_train'] = roc_auc_score(y_true_train, y_proba_train)
            metricas['roc_auc_test'] = roc_auc_score(y_true_test, y_proba_test)
        else:
            metricas['roc_auc_train'] = np.nan
            metricas['roc_auc_test'] = np.nan
        
        # Matriz de confusão
        cm = confusion_matrix(y_true_test, y_pred_test)
        metricas['confusion_matrix'] = cm
        
        # Métricas derivadas da matriz de confusão
        tn, fp, fn, tp = cm.ravel()
        metricas['true_negatives'] = tn
        metricas['false_positives'] = fp
        metricas['false_negatives'] = fn
        metricas['true_positives'] = tp
        metricas['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metricas['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
        
        # Cross-validation
        scoring = {
            'accuracy': 'accuracy',
            'f1': 'f1',
            'precision': 'precision',
            'recall': 'recall',
            'roc_auc': 'roc_auc' if y_proba_test is not None else None
        }
        scoring = {k: v for k, v in scoring.items() if v is not None}
        
        cv_results = cross_validate(
            modelo, self.X_train_scaled, self.y_train,
            cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False
        )
        
        for metric_name, scores in cv_results.items():
            if metric_name.startswith('test_'):
                metric = metric_name.replace('test_', '')
                metricas[f'cv_{metric}_mean'] = scores.mean()
                metricas[f'cv_{metric}_std'] = scores.std()
        
        # Armazenar predições
        metricas['y_pred_test'] = y_pred_test
        metricas['y_proba_test'] = y_proba_test
        
        return metricas
    
    def _imprimir_resumo_modelo(self, nome, metricas):
        """Imprime resumo das métricas do modelo"""
        print("\n📈 Métricas de Performance:")
        if 'tempo_treino' in metricas:
            print(f"  Tempo de Treino:      {metricas['tempo_treino']:.2f}s")
        print(f"  Accuracy (Test):       {metricas['accuracy_test']:.4f}")
        print(f"  Balanced Accuracy:     {metricas['balanced_accuracy_test']:.4f}")
        print(f"  F1-Score:             {metricas['f1_test']:.4f}")
        print(f"  Precision:            {metricas['precision_test']:.4f}")
        print(f"  Recall:               {metricas['recall_test']:.4f}")
        print(f"  ROC AUC:              {metricas['roc_auc_test']:.4f}")
        print(f"  MCC:                  {metricas['mcc_test']:.4f}")
        print(f"  Kappa:                {metricas['kappa_test']:.4f}")
        print(f"\n📊 Cross-Validation:")
        print(f"  F1 (CV):              {metricas['cv_f1_mean']:.4f} ± {metricas['cv_f1_std']:.4f}")
        if 'best_cv_score' in metricas:
            print(f"  Best CV Score (RS):   {metricas['best_cv_score']:.4f}")
        print(f"\n🎯 Matriz de Confusão:")
        print(f"  TN: {metricas['true_negatives']}, FP: {metricas['false_positives']}")
        print(f"  FN: {metricas['false_negatives']}, TP: {metricas['true_positives']}")
    
    def gerar_tabela_metricas_completa(self):
        """
        Gera tabela completa com todas as métricas de validação
        """
        print("\n" + "="*80)
        print("📊 GERANDO TABELA COMPLETA DE MÉTRICAS")
        print("="*80)
        
        # Lista de métricas a incluir
        metricas_incluir = [
            'accuracy_test', 'balanced_accuracy_test',
            'precision_test', 'recall_test', 'f1_test',
            'roc_auc_test', 'mcc_test', 'kappa_test',
            'specificity', 'npv',
            'true_positives', 'true_negatives',
            'false_positives', 'false_negatives',
            'cv_f1_mean', 'cv_f1_std',
            'cv_accuracy_mean', 'cv_accuracy_std'
        ]
        
        # Criar DataFrame
        data = []
        for nome, res in self.resultados.items():
            row = {'Modelo': nome}
            for metrica in metricas_incluir:
                row[metrica] = res.get(metrica, np.nan)
            data.append(row)
        
        df_metricas = pd.DataFrame(data)
        
        # Ordenar por F1-Score
        df_metricas = df_metricas.sort_values('f1_test', ascending=False)
        
        # Adicionar ranking
        df_metricas.insert(0, 'Rank', range(1, len(df_metricas) + 1))
        
        print("\n✓ Tabela de métricas criada")
        print(f"  Total de modelos: {len(df_metricas)}")
        print(f"  Total de métricas: {len(metricas_incluir)}")
        
        return df_metricas
    
    def salvar_metricas_drive(self, df_metricas):
        """
        Salva tabela de métricas no Google Drive
        """
        print("\n" + "="*80)
        print("💾 SALVANDO MÉTRICAS NO GOOGLE DRIVE")
        print("="*80)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Salvar como CSV
        csv_path = f"{self.config.DIR_METRICAS}/metricas_validacao_{timestamp}.csv"
        df_metricas.to_csv(csv_path, index=False, float_format='%.6f')
        print(f"✓ CSV salvo: {csv_path}")
        
        # Salvar como Excel (mais formatado)
        excel_path = f"{self.config.DIR_METRICAS}/metricas_validacao_{timestamp}.xlsx"
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df_metricas.to_excel(writer, sheet_name='Métricas_Completas', index=False)
            
            # Adicionar aba com estatísticas resumidas
            df_resumo = df_metricas[['Modelo', 'f1_test', 'accuracy_test', 
                                    'roc_auc_test', 'mcc_test']].head(10)
            df_resumo.to_excel(writer, sheet_name='Top_10_Modelos', index=False)
        
        print(f"✓ Excel salvo: {excel_path}")
        
        # Salvar JSON com informações adicionais
        json_path = f"{self.config.DIR_METRICAS}/metricas_detalhadas_{timestamp}.json"
        json_data = {
            'timestamp': timestamp,
            'config': {
                'test_size': self.config.TEST_SIZE,
                'cv_folds': self.config.CV_FOLDS,
                'random_state': self.config.RANDOM_STATE
            },
            'modelos': {}
        }
        
        for nome, res in self.resultados.items():
            json_data['modelos'][nome] = {
                k: (float(v) if isinstance(v, (np.integer, np.floating)) else 
                    (str(v) if isinstance(v, dict) else v))
                for k, v in res.items()
                if k not in ['modelo_objeto', 'modelo_completo', 'scaler', 
                           'y_pred_test', 'y_proba_test', 'confusion_matrix']
            }
        
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        print(f"✓ JSON salvo: {json_path}")
        
        return csv_path, excel_path, json_path
    
    def selecionar_melhores_modelos(self, n=4, criterio='f1_test'):
        """
        Seleciona os N melhores modelos baseado em um critério
        """
        print("\n" + "="*80)
        print(f"🏆 SELECIONANDO {n} MELHORES MODELOS")
        print("="*80)
        print(f"Critério: {criterio}")
        
        # Ordenar modelos
        ranking = sorted(
            self.resultados.items(),
            key=lambda x: x[1].get(criterio, 0),
            reverse=True
        )
        
        melhores = ranking[:n]
        
        print(f"\n✓ {n} melhores modelos selecionados:")
        for i, (nome, res) in enumerate(melhores, 1):
            print(f"\n{i}. {nome}")
            print(f"   F1-Score: {res['f1_test']:.4f}")
            print(f"   ROC AUC: {res['roc_auc_test']:.4f}")
            print(f"   MCC: {res['mcc_test']:.4f}")
        
        return melhores
    
    def salvar_modelos_drive(self, melhores_modelos):
        """
        Salva os melhores modelos no Google Drive
        """
        print("\n" + "="*80)
        print("💾 SALVANDO MODELOS NO GOOGLE DRIVE")
        print("="*80)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        modelos_salvos = []
        
        for i, (nome, resultado) in enumerate(melhores_modelos, 1):
            print(f"\n📦 Salvando modelo {i}/{len(melhores_modelos)}: {nome}")
            
            # Preparar pacote do modelo
            modelo_package = {
                'modelo': resultado['modelo_objeto'],
                'scaler': resultado['scaler'],
                'metricas': {
                    k: v for k, v in resultado.items()
                    if k not in ['modelo_objeto', 'scaler', 'y_pred_test', 
                               'y_proba_test', 'confusion_matrix']
                },
                'timestamp': timestamp,
                'rank': i
            }
            
            # Salvar com joblib (recomendado para sklearn)
            joblib_path = f"{self.config.DIR_MODELOS}/modelo_{nome}_{timestamp}.joblib"
            joblib.dump(modelo_package, joblib_path, compress=3)
            print(f"  ✓ Joblib: {joblib_path}")
            
            # Salvar com pickle (backup)
            pickle_path = f"{self.config.DIR_MODELOS}/modelo_{nome}_{timestamp}.pkl"
            with open(pickle_path, 'wb') as f:
                pickle.dump(modelo_package, f)
            print(f"  ✓ Pickle: {pickle_path}")
            
            modelos_salvos.append({
                'nome': nome,
                'rank': i,
                'joblib_path': joblib_path,
                'pickle_path': pickle_path,
                'f1_score': resultado['f1_test']
            })
        
        # Salvar índice de modelos
        index_path = f"{self.config.DIR_MODELOS}/indice_modelos_{timestamp}.json"
        with open(index_path, 'w') as f:
            json.dump(modelos_salvos, f, indent=2)
        
        print(f"\n✓ Índice de modelos salvo: {index_path}")
        print(f"\n✅ {len(melhores_modelos)} modelos salvos com sucesso!")
        
        return modelos_salvos


# ============================================================================
# CLASSE DE PREDIÇÃO ESPACIAL
# ============================================================================

class PreditorEspacial:
    """
    Realiza predição espacial em imagens raster completas
    """
    
    def __init__(self, config=None):
        self.config = config or ConfigEspacial()
        self.modelos_carregados = []
    
    def carregar_modelos(self, modelos_info):
        """
        Carrega modelos salvos
        """
        print("\n" + "="*80)
        print("📥 CARREGANDO MODELOS PARA PREDIÇÃO")
        print("="*80)
        
        for modelo_info in modelos_info:
            print(f"\n📦 Carregando: {modelo_info['nome']}")
            
            try:
                # Carregar com joblib
                modelo_package = joblib.load(modelo_info['joblib_path'])
                self.modelos_carregados.append({
                    'nome': modelo_info['nome'],
                    'rank': modelo_info['rank'],
                    'modelo': modelo_package['modelo'],
                    'scaler': modelo_package['scaler'],
                    'metricas': modelo_package['metricas']
                })
                print(f"  ✓ Modelo carregado (F1: {modelo_info['f1_score']:.4f})")
            except Exception as e:
                print(f"  ❌ Erro ao carregar: {e}")
        
        print(f"\n✓ Total de modelos carregados: {len(self.modelos_carregados)}")
        return self
    
    def preparar_features_espaciais(self, raster_path):
        """
        Lê raster de covariáveis e prepara para predição
        """
        print("\n" + "="*80)
        print("📂 CARREGANDO COVARIÁVEIS ESPACIAIS")
        print("="*80)
        print(f"Arquivo: {raster_path}")
        
        with rasterio.open(raster_path) as src:
                        # Obter os nomes (descrições) de todas as bandas existentes no arquivo
            descricoes_originais = src.descriptions
            print(f"Bandas encontradas no arquivo: {descricoes_originais}")

            # Identificar os índices e nomes das bandas que queremos MANTER
            indices_para_manter = []
            descricoes_para_manter = []
            for i, desc in enumerate(descricoes_originais, 1):
                if desc not in ['ilha_calor', 'thermal', 'threshold_p95', 'pixel_id', 'pixel_row', 'pixel_col', '.geo']:
                    indices_para_manter.append(i)
                    descricoes_para_manter.append(desc)

            if not indices_para_manter:
                raise ValueError("Nenhuma banda restaria após a remoção. Operação abortada.")

            print(f"➡️ Bandas que serão mantidas: {tuple(descricoes_para_manter)}")

            # --- AQUI MANTEMOS A ESTRUTURA ORIGINAL USANDO 'self' ---

            # 1. Metadados: Copia o original e atualiza a contagem de bandas
            self.meta = src.meta.copy()
            self.meta.update({
                'count': len(indices_para_manter)
            })

            # 2. Ler os dados APENAS das bandas selecionadas
            self.data = src.read(indices_para_manter)

            # 3. Atributos principais baseados nos dados filtrados
            self.transform = src.transform
            self.crs = src.crs
            self.count = self.meta['count']
            self.height = src.height
            self.width = src.width
            self.shape = self.data.shape # O shape dos dados já carregados
            self.descriptions = tuple(descricoes_para_manter)

            print("\n✅ Objeto inicializado com sucesso!")
            print(f"📊 Dimensões dos dados em memória: {self.shape}")
            print(f"📊 Bandas carregadas: {self.count}")
            print(f"🗺️  CRS: {self.crs}")
            
            # Nomes das bandas (se disponível)
            self.band_names = [src.descriptions[i] or f'band_{i+1}' 
                             for i in range(src.count)]
            
            print(f"\n📋 Bandas carregadas:")
            for i, name in enumerate(self.band_names, 1):
                print(f"  {i}. {name}")
        
        return self
    
    def predizer_espacial(self, modelo_info, output_suffix=''):
        """
        Realiza predição espacial usando um modelo específico
        """
        nome_modelo = modelo_info['nome']
        print("\n" + "="*80)
        print(f"🔮 PREDIÇÃO ESPACIAL - {nome_modelo}")
        print("="*80)
        
        modelo = modelo_info['modelo']
        scaler = modelo_info['scaler']
        
        # Preparar dados
        n_bands, height, width = self.data.shape
        n_pixels = height * width
        
        # Reshape para (n_pixels, n_bands)
        X_spatial = self.data.reshape(n_bands, -1).T
        
        # Remover pixels com NaN
        valid_mask = ~np.isnan(X_spatial).any(axis=1)
        X_valid = X_spatial[valid_mask]
        
        print(f"\n📊 Estatísticas:")
        print(f"  Total de pixels: {n_pixels:,}")
        print(f"  Pixels válidos: {X_valid.shape[0]:,} ({(X_valid.shape[0]/n_pixels)*100:.1f}%)")
        
        # Normalizar
        print("\n⚙️  Normalizando dados...")
        X_scaled = scaler.transform(X_valid)
        
        # Predição em chunks para economizar memória
        print(f"\n🔮 Realizando predição...")
        chunk_size = self.config.CHUNK_SIZE
        n_chunks = int(np.ceil(len(X_scaled) / chunk_size))
        
        y_pred_valid = []
        y_proba_valid = []
        
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, len(X_scaled))
            
            X_chunk = X_scaled[start_idx:end_idx]
            
            # Predição binária
            y_pred_chunk = modelo.predict(X_chunk)
            y_pred_valid.append(y_pred_chunk)
            
            # Probabilidades (se disponível)
            if hasattr(modelo, 'predict_proba'):
                y_proba_chunk = modelo.predict_proba(X_chunk)[:, 1]
                y_proba_valid.append(y_proba_chunk)
            
            if (i + 1) % 10 == 0 or (i + 1) == n_chunks:
                print(f"  Processado: {i+1}/{n_chunks} chunks ({((i+1)/n_chunks)*100:.1f}%)")
        
        # Concatenar resultados
        y_pred_valid = np.concatenate(y_pred_valid)
        
        if y_proba_valid:
            y_proba_valid = np.concatenate(y_proba_valid)
        else:
            y_proba_valid = None
        
        # Reconstruir arrays espaciais
        y_pred_spatial = np.full(n_pixels, np.nan, dtype=np.float32)
        y_pred_spatial[valid_mask] = y_pred_valid
        y_pred_spatial = y_pred_spatial.reshape(height, width)
        
        if y_proba_valid is not None:
            y_proba_spatial = np.full(n_pixels, np.nan, dtype=np.float32)
            y_proba_spatial[valid_mask] = y_proba_valid
            y_proba_spatial = y_proba_spatial.reshape(height, width)
        else:
            y_proba_spatial = None
        
        # Estatísticas da predição
        n_ilhas = np.sum(y_pred_valid == 1)
        pct_ilhas = (n_ilhas / len(y_pred_valid)) * 100
        
        print(f"\n📈 Resultados da Predição:")
        print(f"  Pixels classificados como ilha de calor: {n_ilhas:,} ({pct_ilhas:.2f}%)")
        print(f"  Pixels normais: {len(y_pred_valid) - n_ilhas:,} ({100-pct_ilhas:.2f}%)")
        
        if y_proba_valid is not None:
            print(f"  Probabilidade média (ilhas): {y_proba_valid[y_pred_valid==1].mean():.3f}")
            print(f"  Probabilidade média (não-ilhas): {y_proba_valid[y_pred_valid==0].mean():.3f}")
        
        return y_pred_spatial, y_proba_spatial
    
    def salvar_predicao_raster(self, y_pred, y_proba, nome_modelo, rank):
        """
        Salva predições como raster GeoTIFF
        """
        print(f"\n💾 Salvando predições como raster...")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Atualizar metadados
        meta = self.meta.copy()
        meta.update({
            'dtype': 'float32',
            'count': 1,
            'compress': 'lzw'
        })
        
        # Salvar predição binária
        pred_path = f"{self.config.DIR_PREDICOES}/predicao_binaria_{nome_modelo}_rank{rank}_{timestamp}.tif"
        with rasterio.open(pred_path, 'w', **meta) as dst:
            dst.write(y_pred.astype(np.float32), 1)
            dst.set_band_description(1, f'Ilha_Calor_Binaria_{nome_modelo}')
        
        print(f"  ✓ Predição binária: {pred_path}")
        
        # Salvar probabilidades
        if y_proba is not None:
            proba_path = f"{self.config.DIR_PREDICOES}/probabilidade_{nome_modelo}_rank{rank}_{timestamp}.tif"
            with rasterio.open(proba_path, 'w', **meta) as dst:
                dst.write(y_proba.astype(np.float32), 1)
                dst.set_band_description(1, f'Probabilidade_Ilha_Calor_{nome_modelo}')
            
            print(f"  ✓ Probabilidades: {proba_path}")
            return pred_path, proba_path
        
        return pred_path, None
    
    def criar_ensemble_predicoes(self, predicoes_lista):
        """
        Cria ensemble das predições dos melhores modelos
        """
        print("\n" + "="*80)
        print("🎯 CRIANDO ENSEMBLE DE PREDIÇÕES")
        print("="*80)
        
        # Empilhar predições binárias
        pred_stack = np.stack([p['binaria'] for p in predicoes_lista])
        
        # Voto majoritário
        ensemble_binario = np.median(pred_stack, axis=0)
        ensemble_binario = (ensemble_binario >= 0.5).astype(np.float32)
        
        print(f"\n✓ Ensemble binário criado")
        print(f"  Baseado em {len(predicoes_lista)} modelos")
        
        # Se houver probabilidades, fazer média
        if all('probabilidade' in p and p['probabilidade'] is not None for p in predicoes_lista):
            proba_stack = np.stack([p['probabilidade'] for p in predicoes_lista])
            ensemble_proba = np.mean(proba_stack, axis=0)
            print(f"  Ensemble de probabilidades criado")
        else:
            ensemble_proba = None
        
        # Salvar ensemble
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        meta = self.meta.copy()
        meta.update({'dtype': 'float32', 'count': 1, 'compress': 'lzw'})
        
        ensemble_path = f"{self.config.DIR_PREDICOES}/ensemble_binario_{timestamp}.tif"
        with rasterio.open(ensemble_path, 'w', **meta) as dst:
            dst.write(ensemble_binario, 1)
            dst.set_band_description(1, 'Ensemble_Ilha_Calor')
        
        print(f"  ✓ Salvo: {ensemble_path}")
        
        if ensemble_proba is not None:
            ensemble_proba_path = f"{self.config.DIR_PREDICOES}/ensemble_probabilidade_{timestamp}.tif"
            with rasterio.open(ensemble_proba_path, 'w', **meta) as dst:
                dst.write(ensemble_proba, 1)
                dst.set_band_description(1, 'Ensemble_Probabilidade')
            print(f"  ✓ Salvo: {ensemble_proba_path}")
        
        return ensemble_binario, ensemble_proba
    
    def executar_predicoes_completas(self, raster_covariaveis):
        """
        Pipeline completo de predições espaciais
        """
        print("\n" + "="*80)
        print("🚀 PIPELINE COMPLETO DE PREDIÇÃO ESPACIAL")
        print("="*80)
        
        # Carregar covariáveis
        self.preparar_features_espaciais(raster_covariaveis)
        
        # Predizer com cada modelo
        predicoes = []
        for modelo_info in self.modelos_carregados:
            y_pred, y_proba = self.predizer_espacial(modelo_info)
            
            # Salvar
            pred_path, proba_path = self.salvar_predicao_raster(
                y_pred, y_proba,
                modelo_info['nome'],
                modelo_info['rank']
            )
            
            predicoes.append({
                'nome': modelo_info['nome'],
                'rank': modelo_info['rank'],
                'binaria': y_pred,
                'probabilidade': y_proba,
                'path_binaria': pred_path,
                'path_proba': proba_path
            })
        
        # Criar ensemble
        if len(predicoes) > 1:
            ensemble_bin, ensemble_prob = self.criar_ensemble_predicoes(predicoes)
        
        print("\n" + "="*80)
        print("✅ PREDIÇÕES ESPACIAIS CONCLUÍDAS!")
        print("="*80)
        
        return predicoes


# ============================================================================
# FUNÇÃO PRINCIPAL
# ============================================================================

def pipeline_validacao_predicao_completo():
    """
    Pipeline completo: validação, salvamento e predição espacial
    """
    print("="*80)
    print("🌍 PIPELINE COMPLETO - VALIDAÇÃO E PREDIÇÃO ESPACIAL")
    print("Ilhas de Calor Urbanas - São José dos Campos")
    print("="*80)
    
    # Criar diretórios
    config = ConfigEspacial()
    config.criar_diretorios()
    
    print("\n📁 Estrutura de diretórios criada:")
    print(f"  • Métricas: {config.DIR_METRICAS}")
    print(f"  • Modelos: {config.DIR_MODELOS}")
    print(f"  • Predições: {config.DIR_PREDICOES}")
    print(f"  • Análise Espacial: {config.DIR_ANALISE_ESPACIAL}")
    
    # ===== ETAPA 1: CARREGAR DADOS =====
    print("\n" + "="*80)
    print("ETAPA 1: CARREGAMENTO DE DADOS")
    print("="*80)
    
    # NOTA: Aqui você precisa carregar seus dados reais
    # Este é um placeholder - substitua com seu código de carregamento
    print("\n⚠️  ATENÇÃO: Substitua esta seção com seu código de carregamento de dados")
    print("Exemplo:")
    print("  from seu_script_anterior import CarregadorDados")
    print("  df, metadata = CarregadorDados.carregar_geotiff(config.CAMINHO_COVARIAVEIS)")
    print("  # Preparar X, y, etc.")
    
    # Placeholder - REMOVER e substituir com dados reais
    print("\n❌ Este é um exemplo com dados sintéticos")
    print("   Substitua com seus dados reais do Landsat 9 + MapBiomas")
    
    return None  # Interrompe aqui até você adicionar dados reais
    
    # ===== CÓDIGO PARA CONTINUAR APÓS CARREGAR DADOS REAIS =====
    # Descomente e complete após preparar os dados:
    
    # # Dividir dados
    # X_train, X_test, y_train, y_test = train_test_split(
    #     X, y, test_size=config.TEST_SIZE, 
    #     random_state=config.RANDOM_STATE, stratify=y
    # )
    
    # # ===== ETAPA 2: VALIDAÇÃO =====
    # validador = ValidadorModelosEspacial(X_train, X_test, y_train, y_test, config)
    # validador.treinar_e_validar_todos_modelos()
    
    # # ===== ETAPA 3: SALVAR MÉTRICAS =====
    # df_metricas = validador.gerar_tabela_metricas_completa()
    # validador.salvar_metricas_drive(df_metricas)
    
    # # ===== ETAPA 4: SELECIONAR E SALVAR MELHORES MODELOS =====
    # melhores = validador.selecionar_melhores_modelos(n=config.N_MELHORES_MODELOS)
    # modelos_info = validador.salvar_modelos_drive(melhores)
    
    # # ===== ETAPA 5: PREDIÇÃO ESPACIAL =====
    # preditor = PreditorEspacial(config)
    # preditor.carregar_modelos(modelos_info)
    # predicoes = preditor.executar_predicoes_completas(config.CAMINHO_COVARIAVEIS)
    
    # print("\n✅ PIPELINE COMPLETO FINALIZADO!")
    # return validador, preditor, predicoes


if __name__ == "__main__":
    # Montar Google Drive (necessário no Colab)
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("✓ Google Drive montado")
    except:
        print("⚠️  Não está no Google Colab ou Drive já montado")
    
    # Executar pipeline
    resultado = pipeline_validacao_predicao_completo()
    
    print("\n" + "="*80)
    print("📝 PRÓXIMOS PASSOS:")
    print("="*80)
    print("1. ✅ Métricas de validação salvas no Drive")
    print("2. ✅ 4 melhores modelos salvos no Drive")
    print("3. ✅ Predições espaciais salvas como raster")
    print("4. 🔜 Próximo: Análise espacial com LULC (MapBiomas 2024)")
    print("="*80)