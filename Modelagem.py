"""
Modelagem Estatística Avançada de Ilhas de Calor
Integração com dados Landsat 9, Índices Espectrais e MapBiomas
São José dos Campos - Verão 2024
"""
#!pip install rasterio -q

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.model_selection import (train_test_split, cross_val_score, 
                                     StratifiedKFold, GridSearchCV, RandomizedSearchCV)
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix, 
                            roc_auc_score, roc_curve, precision_recall_curve,
                            f1_score, accuracy_score, balanced_accuracy_score)

# Modelos de Classificação
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier, ExtraTreesClassifier)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

# Feature Engineering
from sklearn.decomposition import PCA
from sklearn.feature_selection import (SelectKBest, f_classif, RFE, 
                                      mutual_info_classif)

# Estatística
from scipy import stats
from scipy.stats import chi2_contingency
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Visualização
import rasterio
from rasterio.plot import show


# ============================================================================
# CONFIGURAÇÕES CUSTOMIZÁVEIS
# ============================================================================

class ConfigModelagem:
    """Configurações centralizadas para modelagem"""
    
    # Caminhos de arquivos
    CAMINHO_DADOS = "ilhas_calor_dataset_completo.tif"  # GeoTIFF do GEE
    CAMINHO_CSV = "amostras_ilhas_calor.csv"  # CSV alternativo
    
    # Configurações de modelagem
    TEST_SIZE = 0.25
    RANDOM_STATE = 42
    CV_FOLDS = 5
    
    # Limiar customizável
    LIMIAR_PROBABILIDADE = 0.5  # Threshold para classificação
    
    # Features a usar
    BANDAS_LANDSAT = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'swir3']
    INDICES = ['NDVI', 'EVI', 'NDWI', 'NDBI', 'NDMI', 'SAVI', 'BSI', 'UI', 'MNDWI', 'ALBEDO']
    USAR_MAPBIOMAS = True
    
    # Visualização
    FIGSIZE = (16, 12)
    DPI = 100


# ============================================================================
# CLASSE PARA CARREGAMENTO DE DADOS
# ============================================================================

class CarregadorDados:
    """Carrega e preprocessa dados geoespaciais"""
    
    @staticmethod
    def carregar_geotiff(caminho):
        """
        Carrega GeoTIFF exportado do GEE
        
        Returns:
        --------
        df : pd.DataFrame
            DataFrame com todas as bandas
        metadata : dict
            Metadados espaciais
        """
        print("="*70)
        print("📂 CARREGANDO DADOS GEOESPACIAIS")
        print("="*70)
        print(f"Arquivo: {caminho}")
        
        with rasterio.open(caminho) as src:
            # Ler todas as bandas
            data = src.read()
            metadata = {
                'transform': src.transform,
                'crs': src.crs,
                'bounds': src.bounds,
                'width': src.width,
                'height': src.height
            }
            
            # Nomes das bandas
            band_names = [src.descriptions[i] or f'band_{i+1}' 
                         for i in range(src.count)]
            
            print(f"\n✓ Dimensões: {src.height} x {src.width}")
            print(f"✓ Número de bandas: {src.count}")
            print(f"✓ CRS: {src.crs}")
            
        # Converter para DataFrame
        n_pixels = data.shape[1] * data.shape[2]
        df_dict = {}
        
        for i, name in enumerate(band_names):
            df_dict[name] = data[i].flatten()
        
        df = pd.DataFrame(df_dict)
        
        # Adicionar coordenadas
        rows, cols = data.shape[1], data.shape[2]
        df['pixel_row'] = np.repeat(np.arange(rows), cols)
        df['pixel_col'] = np.tile(np.arange(cols), rows)
        
        print(f"\n✓ DataFrame criado: {len(df):,} pixels x {len(df.columns)} variáveis")
        
        return df, metadata
    
    @staticmethod
    def carregar_csv(caminho):
        """Carrega CSV de amostras exportadas do GEE"""
        print(f"📊 Carregando CSV: {caminho}")
        
        df = pd.read_csv(caminho)
        
        # Remover colunas geométricas do GEE
        cols_remover = [col for col in df.columns if '.geo' in col or 'system:index' in col]
        df = df.drop(columns=cols_remover, errors='ignore')
        
        print(f"✓ CSV carregado: {len(df):,} amostras x {len(df.columns)} variáveis")
        
        return df


# ============================================================================
# CLASSE PRINCIPAL DE MODELAGEM
# ============================================================================

class ModeladorIlhasCalor:
    """
    Modelagem estatística completa para predição de ilhas de calor
    """
    
    def __init__(self, config=None):
        self.config = config or ConfigModelagem()
        self.dados = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.modelos = {}
        self.resultados = {}
        self.melhor_modelo = None
        
    def carregar_e_preparar_dados(self, usar_geotiff=True):
        """
        Carrega dados e prepara para modelagem
        """
        if usar_geotiff and Path(self.config.CAMINHO_DADOS).exists():
            self.dados, self.metadata = CarregadorDados.carregar_geotiff(
                self.config.CAMINHO_DADOS
            )
        elif Path(self.config.CAMINHO_CSV).exists():
            self.dados = CarregadorDados.carregar_csv(self.config.CAMINHO_CSV)
            self.metadata = None
        else:
            raise FileNotFoundError(
                "Nenhum arquivo de dados encontrado. "
                "Execute primeiro o script de coleta GEE."
            )
        
        print("\n📋 Estrutura dos dados:")
        print(self.dados.info())
        
        return self
    
    def limpar_dados(self):
        """Remove outliers e valores inválidos"""
        print("\n🧹 Limpando dados...")
        
        n_antes = len(self.dados)
        
        # Remover NaN
        self.dados = self.dados.dropna()
        
        # Remover valores infinitos
        self.dados = self.dados[~self.dados.isin([np.inf, -np.inf]).any(axis=1)]
        
        n_depois = len(self.dados)
        removidos = n_antes - n_depois
        pct_removido = (removidos / n_antes) * 100
        
        print(f"✓ Pixels removidos: {removidos:,} ({pct_removido:.2f}%)")
        print(f"✓ Pixels válidos: {n_depois:,}")
        
        return self
    
    def analise_exploratoria(self):
        """Análise exploratória dos dados"""
        print("\n" + "="*70)
        print("📊 ANÁLISE EXPLORATÓRIA DE DADOS")
        print("="*70)
        
        # Estatísticas da variável resposta
        if 'ilha_calor' in self.dados.columns:
            y = self.dados['ilha_calor']
            n_ilhas = y.sum()
            n_total = len(y)
            pct_ilhas = (n_ilhas / n_total) * 100
            
            print(f"\n🔥 Distribuição da Variável Resposta:")
            print(f"  Classe 0 (Não ilha): {n_total - n_ilhas:,} ({100-pct_ilhas:.2f}%)")
            print(f"  Classe 1 (Ilha):     {n_ilhas:,} ({pct_ilhas:.2f}%)")
            
            if pct_ilhas < 10 or pct_ilhas > 90:
                print("\n⚠️  AVISO: Classes desbalanceadas!")
                print("   Considere usar técnicas de balanceamento.")
        
        # Estatísticas das features
        print("\n📈 Estatísticas Descritivas das Features:")
        
        features_numericas = self.dados.select_dtypes(include=[np.number]).columns
        print(self.dados[features_numericas].describe())
        
        # Correlação com variável resposta
        if 'ilha_calor' in self.dados.columns:
            print("\n🔗 Correlação com Ilha de Calor (Top 10):")
            correlacoes = self.dados[features_numericas].corrwith(
                self.dados['ilha_calor']
            ).sort_values(ascending=False)
            print(correlacoes.head(10))
        
        return self
    
    def selecionar_features(self, metodo='todas'):
        """
        Seleciona features para modelagem
        
        Parameters:
        -----------
        metodo : str
            'todas' - usa todas as features
            'correlacao' - seleciona por correlação
            'mutual_info' - seleciona por informação mútua
            'pca' - usa PCA
        """
        print(f"\n⚙️  Selecionando features (método: {metodo})...")
        
        # Definir features candidatas
        features = []
        
        # Bandas Landsat
        features.extend([b for b in self.config.BANDAS_LANDSAT 
                        if b in self.dados.columns])
        
        # Índices espectrais
        features.extend([idx for idx in self.config.INDICES 
                        if idx in self.dados.columns])
        
        # MapBiomas (se usar)
        if self.config.USAR_MAPBIOMAS and 'landcover' in self.dados.columns:
            features.append('landcover')
        
        print(f"  Features candidatas: {len(features)}")
        
        # Variável resposta
        if 'ilha_calor' not in self.dados.columns:
            raise ValueError("Coluna 'ilha_calor' não encontrada nos dados!")
        
        self.y = self.dados['ilha_calor'].astype(int)
        
        if metodo == 'todas':
            self.X = self.dados[features]
            
        elif metodo == 'correlacao':
            # Selecionar por correlação absoluta > 0.1
            correlacoes = abs(self.dados[features].corrwith(self.y))
            features_selecionadas = correlacoes[correlacoes > 0.1].index.tolist()
            self.X = self.dados[features_selecionadas]
            print(f"  Features selecionadas por correlação: {len(features_selecionadas)}")
            
        elif metodo == 'mutual_info':
            # Selecionar por informação mútua
            X_temp = self.dados[features].fillna(0)
            mi_scores = mutual_info_classif(X_temp, self.y, random_state=self.config.RANDOM_STATE)
            mi_df = pd.DataFrame({'feature': features, 'mi_score': mi_scores})
            mi_df = mi_df.sort_values('mi_score', ascending=False)
            
            # Selecionar top 15 ou features com MI > 0.01
            threshold = max(0.01, mi_df['mi_score'].quantile(0.5))
            features_selecionadas = mi_df[mi_df['mi_score'] > threshold]['feature'].tolist()
            self.X = self.dados[features_selecionadas]
            print(f"  Features selecionadas por MI: {len(features_selecionadas)}")
        
        print(f"\n✓ Features finais ({len(self.X.columns)}):")
        for f in self.X.columns:
            print(f"  • {f}")
        
        return self
    
    def analisar_multicolinearidade(self):
        """Analisa multicolinearidade usando VIF"""
        print("\n🔍 Análise de Multicolinearidade (VIF)...")
        
        # Calcular VIF para cada feature
        X_numeric = self.X.select_dtypes(include=[np.number])
        
        if len(X_numeric.columns) > 1:
            vif_data = pd.DataFrame()
            vif_data["Feature"] = X_numeric.columns
            vif_data["VIF"] = [variance_inflation_factor(X_numeric.values, i) 
                              for i in range(len(X_numeric.columns))]
            vif_data = vif_data.sort_values("VIF", ascending=False)
            
            print("\nVIF (Variance Inflation Factor):")
            print(vif_data)
            
            # Avisos
            high_vif = vif_data[vif_data["VIF"] > 10]
            if len(high_vif) > 0:
                print("\n⚠️  Features com VIF > 10 (alta colinearidade):")
                print(high_vif)
        
        return self
    
    def preparar_treino_teste(self):
        """Divide dados em treino e teste"""
        print("\n✂️  Dividindo dados em treino e teste...")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y,
            test_size=self.config.TEST_SIZE,
            random_state=self.config.RANDOM_STATE,
            stratify=self.y  # Manter proporção das classes
        )
        
        print(f"  Treino: {len(self.X_train):,} amostras")
        print(f"  Teste:  {len(self.X_test):,} amostras")
        
        # Normalizar dados
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("✓ Dados normalizados")
        
        return self
    
    def treinar_modelos_completo(self, usar_random_search=True, n_iter=10):
        """
        Treina suite completa de modelos com otimização de hiperparâmetros
        
        Parameters:
        -----------
        usar_random_search : bool
            Se True, usa RandomizedSearchCV para otimizar hiperparâmetros
        n_iter : int
            Número de iterações para RandomizedSearchCV
        """
        print("\n" + "="*70)
        print("🤖 TREINAMENTO DE MODELOS DE CLASSIFICAÇÃO")
        if usar_random_search:
            print(f"🔧 Com otimização RandomizedSearchCV ({n_iter} iterações)")
        print("="*70)
        
        # Configurar validação cruzada estratificada
        cv = StratifiedKFold(n_splits=self.config.CV_FOLDS, 
                           shuffle=True, 
                           random_state=self.config.RANDOM_STATE)
        
        # Configurar modelos e espaços de busca
        modelos_config = self._configurar_modelos_e_parametros(usar_random_search, n_iter, cv)
        
        # Treinar cada modelo
        for nome, config in modelos_config.items():
            print(f"\n{'='*70}")
            print(f"📊 Treinando: {nome}")
            print('='*70)
            
            try:
                modelo = config['modelo']
                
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
                
                # Probabilidades (se disponível)
                if hasattr(modelo_final, 'predict_proba'):
                    y_proba_test = modelo_final.predict_proba(self.X_test_scaled)[:, 1]
                else:
                    y_proba_test = None
                
                # Métricas
                metricas = {
                    'modelo': modelo_final,
                    'modelo_completo': modelo,  # Guarda RandomizedSearchCV se usado
                    'accuracy_train': accuracy_score(self.y_train, y_pred_train),
                    'accuracy_test': accuracy_score(self.y_test, y_pred_test),
                    'balanced_accuracy': balanced_accuracy_score(self.y_test, y_pred_test),
                    'f1_score': f1_score(self.y_test, y_pred_test),
                    'y_pred_test': y_pred_test,
                    'y_proba_test': y_proba_test,
                    'tempo_treino': tempo_treino
                }
                
                # ROC AUC
                if y_proba_test is not None:
                    metricas['roc_auc'] = roc_auc_score(self.y_test, y_proba_test)
                
                # Cross-validation no modelo final
                cv_scores = cross_val_score(
                    modelo_final, self.X_train_scaled, self.y_train,
                    cv=cv, scoring='f1', n_jobs=-1
                )
                metricas['cv_f1_mean'] = cv_scores.mean()
                metricas['cv_f1_std'] = cv_scores.std()
                
                # Matriz de confusão
                metricas['confusion_matrix'] = confusion_matrix(self.y_test, y_pred_test)
                
                # Guardar melhores parâmetros se RandomizedSearchCV foi usado
                if usar_random_search and hasattr(modelo, 'best_params_'):
                    metricas['best_params'] = modelo.best_params_
                    metricas['best_cv_score'] = modelo.best_score_
                
                self.resultados[nome] = metricas
                
                # Imprimir resultados
                print(f"\n📈 Métricas de Performance:")
                print(f"  Tempo de Treino:     {tempo_treino:.2f}s")
                print(f"  Accuracy (Treino):   {metricas['accuracy_train']:.4f}")
                print(f"  Accuracy (Teste):    {metricas['accuracy_test']:.4f}")
                print(f"  Balanced Accuracy:   {metricas['balanced_accuracy']:.4f}")
                print(f"  F1-Score:            {metricas['f1_score']:.4f}")
                if 'roc_auc' in metricas:
                    print(f"  ROC AUC:             {metricas['roc_auc']:.4f}")
                print(f"  CV F1 (média±std):   {metricas['cv_f1_mean']:.4f} ± {metricas['cv_f1_std']:.4f}")
                
                print(f"\n📋 Matriz de Confusão:")
                print(metricas['confusion_matrix'])
                
            except Exception as e:
                print(f"❌ Erro ao treinar {nome}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n" + "="*70)
        print("✅ TREINAMENTO CONCLUÍDO!")
        print("="*70)
        
        return self
    
    def _configurar_modelos_e_parametros(self, usar_random_search, n_iter, cv):
        """
        Configura modelos e espaços de busca de hiperparâmetros
        """
        if not usar_random_search:
            # Configuração padrão sem otimização
            return {
                'Logistic Regression': {
                    'modelo': LogisticRegression(
                        random_state=self.config.RANDOM_STATE,
                        max_iter=1000,
                        class_weight='balanced',
                        n_jobs=-1
                    )
                },
                'Random Forest': {
                    'modelo': RandomForestClassifier(
                        n_estimators=100,
                        max_depth=15,
                        min_samples_split=10,
                        random_state=self.config.RANDOM_STATE,
                        class_weight='balanced',
                        n_jobs=-1
                    )
                },
                'Gradient Boosting': {
                    'modelo': GradientBoostingClassifier(
                        n_estimators=100,
                        learning_rate=0.1,
                        max_depth=5,
                        random_state=self.config.RANDOM_STATE
                    )
                },
                'Extra Trees': {
                    'modelo': ExtraTreesClassifier(
                        n_estimators=100,
                        max_depth=15,
                        random_state=self.config.RANDOM_STATE,
                        class_weight='balanced',
                        n_jobs=-1
                    )
                },
                'SVM (RBF)': {
                    'modelo': SVC(
                        kernel='rbf',
                        C=1.0,
                        gamma='scale',
                        probability=True,
                        class_weight='balanced',
                        random_state=self.config.RANDOM_STATE
                    )
                },
                'MLP Neural Network': {
                    'modelo': MLPClassifier(
                        hidden_layer_sizes=(100, 50),
                        max_iter=500,
                        random_state=self.config.RANDOM_STATE,
                        early_stopping=True
                    )
                },
                'K-Nearest Neighbors': {
                    'modelo': KNeighborsClassifier(
                        n_neighbors=5,
                        weights='distance',
                        n_jobs=-1
                    )
                }
            }
        
        # Configuração com RandomizedSearchCV
        # Espaços de busca baseados em boas práticas
        
        # 1. Logistic Regression
        param_dist_lr = {
            'C': [0.01, 0.1, 1.0, 10.0, 100.0],
            'penalty': ['l2'],
            'solver': ['lbfgs', 'liblinear', 'saga'],
            'max_iter': [1000]
        }
        
        # 2. Random Forest
        param_dist_rf = {
            'n_estimators': [50, 100, 150, 200],
            'max_depth': [10, 15, 20, 25, None],
            'min_samples_split': [2, 5, 10, 15],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', 0.5],
            'class_weight': ['balanced', 'balanced_subsample']
        }
        
        # 3. Gradient Boosting
        param_dist_gb = {
            'n_estimators': [50, 100, 150, 200],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 4, 5, 6],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'subsample': [0.8, 0.9, 1.0]
        }
        
        # 4. Extra Trees
        param_dist_et = {
            'n_estimators': [50, 100, 150, 200],
            'max_depth': [10, 15, 20, 25, None],
            'min_samples_split': [2, 5, 10, 15],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', 0.5],
            'class_weight': ['balanced', 'balanced_subsample']
        }
        
        # 5. SVM
        param_dist_svm = {
            'C': [0.1, 1.0, 10.0, 50.0, 100.0],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            'kernel': ['rbf', 'poly'],
            'degree': [2, 3]  # Apenas para kernel poly
        }
        
        # 6. MLP Neural Network
        param_dist_mlp = {
            'hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 100), (150, 75)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate': ['constant', 'adaptive'],
            'max_iter': [500]
        }
        
        # 7. K-Nearest Neighbors
        param_dist_knn = {
            'n_neighbors': [3, 5, 7, 9, 11, 15],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan', 'minkowski'],
            'p': [1, 2]
        }
        
        # Criar RandomizedSearchCV para cada modelo
        return {
            'Logistic Regression': {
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
            'Random Forest': {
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
            'Gradient Boosting': {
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
            'Extra Trees': {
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
            'SVM (RBF)': {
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
            'MLP Neural Network': {
                'modelo': RandomizedSearchCV(
                    MLPClassifier(
                        random_state=self.config.RANDOM_STATE,
                        early_stopping=True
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
            'K-Nearest Neighbors': {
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
            }
        }
    
    def gerar_ranking_modelos(self):
        """Gera ranking dos modelos por F1-Score"""
        print("\n" + "="*70)
        print("🏆 RANKING DE MODELOS")
        print("="*70)
        
        ranking = sorted(
            self.resultados.items(),
            key=lambda x: x[1]['f1_score'],
            reverse=True
        )
        
        print("\n📊 Por F1-Score (Teste):\n")
        for i, (nome, res) in enumerate(ranking, 1):
            print(f"{i}. {nome}")
            print(f"   F1-Score: {res['f1_score']:.4f}")
            print(f"   Balanced Acc: {res['balanced_accuracy']:.4f}")
            if 'roc_auc' in res:
                print(f"   ROC AUC: {res['roc_auc']:.4f}")
            print(f"   CV F1: {res['cv_f1_mean']:.4f} ± {res['cv_f1_std']:.4f}")
            print()
        
        # Selecionar melhor modelo
        self.melhor_modelo_nome = ranking[0][0]
        self.melhor_modelo = ranking[0][1]['modelo']
        
        print(f"✨ Melhor Modelo: {self.melhor_modelo_nome}")
        
        return ranking
    
    def analisar_importancia_features(self, modelo_nome=None):
        """Analisa importância das features"""
        if modelo_nome is None:
            modelo_nome = self.melhor_modelo_nome
        
        print(f"\n🔍 Análise de Importância das Features: {modelo_nome}")
        
        modelo = self.resultados[modelo_nome]['modelo']
        
        # Random Forest / Extra Trees / Gradient Boosting
        if hasattr(modelo, 'feature_importances_'):
            importances = modelo.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            print("\nTop 15 Features Mais Importantes:")
            for i in range(min(15, len(indices))):
                idx = indices[i]
                print(f"{i+1}. {self.X.columns[idx]}: {importances[idx]:.4f}")
        
        # Logistic Regression / LDA
        elif hasattr(modelo, 'coef_'):
            coefs = abs(modelo.coef_[0])
            indices = np.argsort(coefs)[::-1]
            
            print("\nTop 15 Features Mais Importantes (|coef|):")
            for i in range(min(15, len(indices))):
                idx = indices[i]
                print(f"{i+1}. {self.X.columns[idx]}: {coefs[idx]:.4f}")
        
        return self
    
    def plotar_resultados_completos(self, modelo_nome=None):
        """Cria visualizações completas dos resultados"""
        if modelo_nome is None:
            modelo_nome = self.melhor_modelo_nome
        
        resultado = self.resultados[modelo_nome]
        
        fig = plt.figure(figsize=self.config.FIGSIZE)
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Matriz de Confusão
        ax1 = fig.add_subplot(gs[0, 0])
        cm = resultado['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1)
        ax1.set_title('Matriz de Confusão')
        ax1.set_ylabel('Real')
        ax1.set_xlabel('Predito')
        
        # 2. ROC Curve
        if resultado['y_proba_test'] is not None:
            ax2 = fig.add_subplot(gs[0, 1])
            fpr, tpr, _ = roc_curve(self.y_test, resultado['y_proba_test'])
            ax2.plot(fpr, tpr, linewidth=2, label=f'AUC = {resultado["roc_auc"]:.3f}')
            ax2.plot([0, 1], [0, 1], 'k--', linewidth=1)
            ax2.set_xlabel('Taxa de Falsos Positivos')
            ax2.set_ylabel('Taxa de Verdadeiros Positivos')
            ax2.set_title('Curva ROC')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 3. Precision-Recall Curve
        if resultado['y_proba_test'] is not None:
            ax3 = fig.add_subplot(gs[0, 2])
            precision, recall, _ = precision_recall_curve(
                self.y_test, resultado['y_proba_test']
            )
            ax3.plot(recall, precision, linewidth=2)
            ax3.set_xlabel('Recall')
            ax3.set_ylabel('Precision')
            ax3.set_title('Curva Precision-Recall')
            ax3.grid(True, alpha=0.3)
        
        # 4. Distribuição de Probabilidades
        if resultado['y_proba_test'] is not None:
            ax4 = fig.add_subplot(gs[1, 0])
            ax4.hist(resultado['y_proba_test'][self.y_test == 0], 
                    bins=50, alpha=0.5, label='Não Ilha', color='blue')
            ax4.hist(resultado['y_proba_test'][self.y_test == 1], 
                    bins=50, alpha=0.5, label='Ilha', color='red')
            ax4.axvline(self.config.LIMIAR_PROBABILIDADE, 
                       color='black', linestyle='--', linewidth=2, label='Threshold')
            ax4.set_xlabel('Probabilidade Predita')
            ax4.set_ylabel('Frequência')
            ax4.set_title('Distribuição de Probabilidades')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        # 5. Feature Importances
        ax5 = fig.add_subplot(gs[1, 1:])
        modelo = resultado['modelo']
        if hasattr(modelo, 'feature_importances_'):
            importances = modelo.feature_importances_
            indices = np.argsort(importances)[::-1][:15]
            ax5.barh(range(len(indices)), importances[indices])
            ax5.set_yticks(range(len(indices)))
            ax5.set_yticklabels([self.X.columns[i] for i in indices])
            ax5.set_xlabel('Importância')
            ax5.set_title('Top 15 Features Mais Importantes')
            ax5.invert_yaxis()
            ax5.grid(True, alpha=0.3, axis='x')
        
        # 6. Comparação de Modelos (F1-Score)
        ax6 = fig.add_subplot(gs[2, :])
        modelos = list(self.resultados.keys())
        f1_scores = [self.resultados[m]['f1_score'] for m in modelos]
        colors = ['red' if m == modelo_nome else 'steelblue' for m in modelos]
        ax6.barh(modelos, f1_scores, color=colors)
        ax6.set_xlabel('F1-Score')
        ax6.set_title('Comparação de Todos os Modelos')
        ax6.grid(True, alpha=0.3, axis='x')
        
        plt.suptitle(f'Análise Completa - {modelo_nome}', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        return fig
    
    def exportar_predicoes(self, caminho_saida='predicoes_ilhas_calor.csv',
                          incluir_probabilidades=True):
        """Exporta predições para arquivo"""
        print(f"\n💾 Exportando predições para: {caminho_saida}")
        
        # Fazer predições no conjunto de teste
        modelo = self.melhor_modelo
        y_pred = modelo.predict(self.X_test_scaled)
        
        # Criar DataFrame de resultados
        resultados_df = pd.DataFrame({
            'real': self.y_test.values,
            'predicao': y_pred
        })
        
        # Adicionar probabilidades se disponível
        if incluir_probabilidades and hasattr(modelo, 'predict_proba'):
            y_proba = modelo.predict_proba(self.X_test_scaled)
            resultados_df['prob_nao_ilha'] = y_proba[:, 0]
            resultados_df['prob_ilha'] = y_proba[:, 1]
        
        # Adicionar features originais
        resultados_df = pd.concat([
            resultados_df.reset_index(drop=True),
            self.X_test.reset_index(drop=True)
        ], axis=1)
        
        # Salvar
        resultados_df.to_csv(caminho_saida, index=False)
        print(f"✓ Exportado: {len(resultados_df):,} predições")
        
        return resultados_df
    
    def pipeline_completo(self, usar_geotiff=True, metodo_selecao='todas', 
                         otimizar_hiperparametros=True, n_iter_random_search=30):
        """
        Executa pipeline completo de modelagem
        
        Parameters:
        -----------
        usar_geotiff : bool
            Se True, carrega dados do GeoTIFF, senão usa CSV
        metodo_selecao : str
            Método de seleção de features ('todas', 'correlacao', 'mutual_info')
        otimizar_hiperparametros : bool
            Se True, usa RandomizedSearchCV para otimizar hiperparâmetros
        n_iter_random_search : int
            Número de iterações para RandomizedSearchCV (padrão: 10)
        """
        print("\n" + "="*70)
        print("🚀 PIPELINE COMPLETO DE MODELAGEM")
        print("="*70)
        
        # 1. Carregar dados
        self.carregar_e_preparar_dados(usar_geotiff)
        
        # 2. Limpar dados
        self.limpar_dados()
        
        # 3. Análise exploratória
        self.analise_exploratoria()
        
        # 4. Selecionar features
        self.selecionar_features(metodo=metodo_selecao)
        
        # 5. Analisar multicolinearidade
        self.analisar_multicolinearidade()
        
        # 6. Preparar treino/teste
        self.preparar_treino_teste()
        
        # 7. Treinar modelos (com ou sem otimização)
        self.treinar_modelos_completo(
            usar_random_search=otimizar_hiperparametros,
            n_iter=n_iter_random_search
        )
        
        # 8. Gerar ranking
        ranking = self.gerar_ranking_modelos()
        
        # 9. Analisar importância
        self.analisar_importancia_features()
        
        # 10. Visualizar
        fig = self.plotar_resultados_completos()
        plt.savefig('resultados_modelagem_ilhas_calor.png', 
                   dpi=self.config.DPI, bbox_inches='tight')
        print("\n✓ Gráficos salvos: resultados_modelagem_ilhas_calor.png")
        
        # 11. Exportar predições
        self.exportar_predicoes()
        
        print("\n" + "="*70)
        print("✅ PIPELINE COMPLETO FINALIZADO!")
        print("="*70)
        
        return self


# ============================================================================
# EXECUÇÃO PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    
    print("="*70)
    print("MODELAGEM ESTATÍSTICA DE ILHAS DE CALOR")
    print("São José dos Campos - Verão 2024")
    print("="*70)
    
    # Configurar caminhos (ajuste conforme necessário)
    config = ConfigModelagem()
    
    # Se você baixou o GeoTIFF do GEE:
    config.CAMINHO_DADOS = "/home/mira/Desktop/ESTAP/ilhas_calor_dataset_completo.tif"
    
    # Ou se você está usando o CSV de amostras:
    config.CAMINHO_CSV = "/home/mira/Desktop/ESTAP/amostras_ilhas_calor.csv"
    
    # Criar modelador
    modelador = ModeladorIlhasCalor(config)
    
    # Executar pipeline completo
    modelador.pipeline_completo(
        usar_geotiff=False,  # Mudar para True se tiver o GeoTIFF
        metodo_selecao='todas',  # Opções: 'todas', 'correlacao', 'mutual_info'
        otimizar_hiperparametros=True,  # True = usa RandomizedSearchCV
        n_iter_random_search=30  # Número de iterações para otimização
    )
    
    print("\n💡 PRÓXIMOS PASSOS:")
    print("1. Analise os gráficos gerados")
    print("2. Experimente diferentes métodos de seleção de features")
    print("3. Ajuste hiperparâmetros do melhor modelo")
    print("4. Use as predições para criar mapas finais no QGIS/ArcGIS")
    
    print("\n" + "="*70)
    print("Script finalizado!")
    print("="*70)