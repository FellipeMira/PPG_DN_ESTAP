"""
SCRIPT COMPLETO DE INTEGRAÇÃO
Pipeline end-to-end: Dados → Validação → Modelos → Predição Espacial → Análise

Execute este script no Google Colab com Drive montado
"""

import numpy as np
import pandas as pd
import rasterio
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Importar classes do script anterior
# (Certifique-se de que o script de validação está disponível)


# ============================================================================
# CONFIGURAÇÃO GLOBAL
# ============================================================================

class Config:
    """Configuração centralizada do projeto"""
    
    # Google Drive - ajuste se necessário
    DRIVE_ROOT = "/content/drive/MyDrive/Ilhas_Calor_Verao2024"
    
    # Arquivos de entrada
    COVARIAVEIS_TIF = f"{DRIVE_ROOT}/covariaveis_Sao_Jose_dos_Campos_verao2024.tif"
    COVARIAVEIS_CSV = f"{DRIVE_ROOT}/covariaveis_Sao_Jose_dos_Campos_verao2024_samples.csv"
    LIMIAR_P95_TIF = f"{DRIVE_ROOT}/percentis_termicos_05_95_sjc.tif"
    
    # Diretórios de saída
    DIR_METRICAS = f"{DRIVE_ROOT}/metricas"
    DIR_MODELOS = f"{DRIVE_ROOT}/modelos"
    DIR_PREDICOES = f"{DRIVE_ROOT}/predicoes_espaciais"
    DIR_ANALISE = f"{DRIVE_ROOT}/analise_espacial"
    DIR_VISUALIZACAO = f"{DRIVE_ROOT}/visualizacoes"
    
    # Parâmetros
    USAR_CSV = True  # True = usar CSV de amostras, False = usar GeoTIFF completo
    N_MELHORES_MODELOS = 4
    RANDOM_STATE = 42
    TEST_SIZE = 0.25


# ============================================================================
# FUNÇÃO 1: CARREGAR E PREPARAR DADOS
# ============================================================================

def carregar_dados(config):
    """
    Carrega covariáveis e cria variável resposta
    """
    print("="*80)
    print("📂 ETAPA 1: CARREGAMENTO E PREPARAÇÃO DE DADOS")
    print("="*80)
    
    if config.USAR_CSV and Path(config.COVARIAVEIS_CSV).exists():
        # Opção 1: Carregar CSV (mais rápido para protótipo)
        print(f"\n📊 Carregando CSV: {config.COVARIAVEIS_CSV}")
        df = pd.read_csv(config.COVARIAVEIS_CSV)
        
        # Remover colunas geométricas do GEE
        cols_remover = [col for col in df.columns if '.geo' in col or 'system:index' in col]
        df = df.drop(columns=cols_remover, errors='ignore')
        
    elif Path(config.COVARIAVEIS_TIF).exists():
        # Opção 2: Carregar GeoTIFF completo
        print(f"\n🗺️  Carregando GeoTIFF: {config.COVARIAVEIS_TIF}")
        with rasterio.open(config.COVARIAVEIS_TIF) as src:
            data = src.read()
            band_names = [src.descriptions[i] or f'band_{i+1}' 
                         for i in range(src.count)]
        
        # Converter para DataFrame
        df_dict = {}
        for i, name in enumerate(band_names):
            df_dict[name] = data[i].flatten()
        df = pd.DataFrame(df_dict)
        
    else:
        raise FileNotFoundError(
            "Nenhum arquivo de covariáveis encontrado!\n"
            f"Procurado em:\n  - {config.COVARIAVEIS_CSV}\n  - {config.COVARIAVEIS_TIF}"
        )
    
    print(f"\n✓ Dados carregados: {len(df):,} amostras × {len(df.columns)} variáveis")
    
    # ===== CRIAR VARIÁVEL RESPOSTA =====
    print("\n🔥 Criando variável resposta (ilha_calor)...")
    
    # Se já existe, usar
    if 'ilha_calor' in df.columns:
        print("  ✓ Variável 'ilha_calor' já existe nos dados")
        y = df['ilha_calor']
    
    # Senão, criar usando limiar P95
    elif 'thermal' in df.columns:
        print("  Calculando a partir de 'thermal' e limiar P95...")
        
        # Tentar carregar P95 do arquivo
        if Path(config.LIMIAR_P95_TIF).exists():
            with rasterio.open(config.LIMIAR_P95_TIF) as src:
                p95_data = src.read(1).flatten()
            
            # Se tamanhos compatíveis
            if len(p95_data) == len(df):
                df['threshold_p95'] = p95_data
                df['ilha_calor'] = (df['thermal'] > df['threshold_p95']).astype(int)
            else:
                # Usar percentil 95 dos próprios dados
                p95_threshold = df['thermal'].quantile(0.95)
                df['ilha_calor'] = (df['thermal'] > p95_threshold).astype(int)
                print(f"  Usando P95 local: {p95_threshold:.2f}°C")
        else:
            # Usar percentil 95 dos próprios dados
            p95_threshold = df['thermal'].quantile(0.95)
            df['ilha_calor'] = (df['thermal'] > p95_threshold).astype(int)
            print(f"  Usando P95 local: {p95_threshold:.2f}°C")
        
        y = df['ilha_calor']
    
    else:
        raise ValueError("Não foi possível criar variável resposta. Falta 'thermal' ou 'ilha_calor'.")
    
    # Estatísticas da variável resposta
    n_ilhas = y.sum()
    pct_ilhas = (n_ilhas / len(y)) * 100
    print(f"\n📊 Distribuição da variável resposta:")
    print(f"  Não-ilha (0): {len(y) - n_ilhas:,} ({100-pct_ilhas:.2f}%)")
    print(f"  Ilha (1):     {n_ilhas:,} ({pct_ilhas:.2f}%)")
    
    # ===== SELECIONAR FEATURES =====
    print("\n⚙️  Selecionando features para modelagem...")
    
    # Features a EXCLUIR
    excluir = ['ilha_calor', 'thermal', 'threshold_p95', 'pixel_id', 
               'pixel_row', 'pixel_col', '.geo']
    
    # Selecionar features numéricas
    features = [col for col in df.columns 
               if col not in excluir and 
               not any(ex in col for ex in excluir) and
               df[col].dtype in ['float64', 'int64', 'float32', 'int32']]
    
    X = df[features].copy()
    
    print(f"✓ Features selecionadas: {len(features)}")
    for f in features:
        print(f"  • {f}")
    
    # Limpar dados
    print("\n🧹 Limpando dados...")
    # Remover NaN
    mask_valid = ~(X.isnan().any(axis=1) | y.isna())
    X = X[mask_valid]
    y = y[mask_valid]
    
    # Remover infinitos
    mask_finite = ~(X.isin([np.inf, -np.inf]).any(axis=1))
    X = X[mask_finite]
    y = y[mask_finite]
    
    print(f"✓ Dados limpos: {len(X):,} amostras válidas")
    
    return X, y, df, features


# ============================================================================
# FUNÇÃO 2: PIPELINE COMPLETO
# ============================================================================

def executar_pipeline_completo(config):
    """
    Executa pipeline end-to-end completo
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import classification_report
    
    # Importar classes (ajuste conforme seu ambiente)
    # Assumindo que as classes estão no mesmo notebook/arquivo
    # Se não, faça: from seu_modulo import ValidadorModelosEspacial, PreditorEspacial
    
    print("="*80)
    print("🚀 PIPELINE COMPLETO - ILHAS DE CALOR URBANAS")
    print("="*80)
    
    # Criar estrutura de diretórios
    for dir_path in [config.DIR_METRICAS, config.DIR_MODELOS, 
                    config.DIR_PREDICOES, config.DIR_ANALISE, 
                    config.DIR_VISUALIZACAO]:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print("\n✓ Estrutura de diretórios criada")
    
    # ===== ETAPA 1: DADOS =====
    X, y, df_completo, features = carregar_dados(config)
    
    # ===== ETAPA 2: SPLIT =====
    print("\n" + "="*80)
    print("📊 ETAPA 2: DIVISÃO TREINO/TESTE")
    print("="*80)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )
    
    print(f"\n✓ Dados divididos:")
    print(f"  Treino: {len(X_train):,} amostras")
    print(f"  Teste:  {len(X_test):,} amostras")
    
    # ===== ETAPA 3: VALIDAÇÃO =====
    print("\n" + "="*80)
    print("🤖 ETAPA 3: TREINAMENTO E VALIDAÇÃO")
    print("="*80)
    
    # Instanciar validador
    validador = ValidadorModelosEspacial(
        X_train, X_test, y_train, y_test,
        config=ConfigEspacial()
    )
    
    # Treinar todos os modelos
    validador.treinar_e_validar_todos_modelos()
    
    # ===== ETAPA 4: SALVAR MÉTRICAS =====
    print("\n" + "="*80)
    print("💾 ETAPA 4: SALVANDO MÉTRICAS")
    print("="*80)
    
    df_metricas = validador.gerar_tabela_metricas_completa()
    print("\n📊 Top 5 Modelos por F1-Score:")
    print(df_metricas[['Rank', 'Modelo', 'f1_test', 'roc_auc_test', 'mcc_test']].head())
    
    csv_path, excel_path, json_path = validador.salvar_metricas_drive(df_metricas)
    
    # ===== ETAPA 5: SALVAR MODELOS =====
    print("\n" + "="*80)
    print("💾 ETAPA 5: SALVANDO MELHORES MODELOS")
    print("="*80)
    
    melhores_modelos = validador.selecionar_melhores_modelos(n=config.N_MELHORES_MODELOS)
    modelos_info = validador.salvar_modelos_drive(melhores_modelos)
    
    # ===== ETAPA 6: PREDIÇÃO ESPACIAL =====
    print("\n" + "="*80)
    print("🗺️  ETAPA 6: PREDIÇÃO ESPACIAL")
    print("="*80)
    
    # Verificar se há GeoTIFF para predição espacial
    if Path(config.COVARIAVEIS_TIF).exists():
        preditor = PreditorEspacial(ConfigEspacial())
        preditor.carregar_modelos(modelos_info)
        predicoes = preditor.executar_predicoes_completas(config.COVARIAVEIS_TIF)
        
        print("\n✓ Predições espaciais concluídas!")
    else:
        print("\n⚠️  GeoTIFF não encontrado. Pulando predição espacial completa.")
        print(f"   Para fazer predição espacial, forneça: {config.COVARIAVEIS_TIF}")
        predicoes = None
    
    # ===== RESUMO FINAL =====
    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETO FINALIZADO!")
    print("="*80)
    
    print("\n📁 Arquivos gerados:")
    print(f"\n📊 Métricas:")
    print(f"  • {csv_path}")
    print(f"  • {excel_path}")
    print(f"  • {json_path}")
    
    print(f"\n🤖 Modelos ({len(modelos_info)}):")
    for modelo in modelos_info:
        print(f"  • {modelo['nome']} (F1: {modelo['f1_score']:.4f})")
        print(f"    {modelo['joblib_path']}")
    
    if predicoes:
        print(f"\n🗺️  Predições Espaciais ({len(predicoes)}):")
        for pred in predicoes:
            print(f"  • {pred['nome']}: {pred['path_binaria']}")
    
    print("\n" + "="*80)
    print("🔬 PRÓXIMA ETAPA: ANÁLISE ESPACIAL COM LULC")
    print("="*80)
    print("\nAgora você pode:")
    print("  1. Analisar as métricas em Excel")
    print("  2. Carregar os modelos salvos")
    print("  3. Visualizar predições no QGIS/ArcGIS")
    print("  4. Realizar análise espacial com MapBiomas LULC")
    
    return {
        'validador': validador,
        'preditor': preditor if predicoes else None,
        'metricas': df_metricas,
        'modelos_info': modelos_info,
        'predicoes': predicoes
    }


# ============================================================================
# SCRIPT PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    
    print("="*80)
    print("🌍 SISTEMA COMPLETO DE ANÁLISE DE ILHAS DE CALOR")
    print("São José dos Campos - Verão 2024")
    print("="*80)
    
    # ===== 1. MONTAR GOOGLE DRIVE =====
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("\n✓ Google Drive montado com sucesso!")
    except ImportError:
        print("\n⚠️  Não está no Google Colab ou Drive já montado")
    except Exception as e:
        print(f"\n❌ Erro ao montar Drive: {e}")
    
    # ===== 2. VERIFICAR ARQUIVOS =====
    config = Config()
    
    print("\n" + "="*80)
    print("🔍 VERIFICANDO ARQUIVOS DE ENTRADA")
    print("="*80)
    
    arquivos_necessarios = {
        'Covariáveis (CSV)': config.COVARIAVEIS_CSV,
        'Covariáveis (TIF)': config.COVARIAVEIS_TIF,
        'Limiar P95': config.LIMIAR_P95_TIF
    }
    
    arquivos_encontrados = []
    for nome, caminho in arquivos_necessarios.items():
        existe = Path(caminho).exists()
        status = "✓" if existe else "✗"
        print(f"{status} {nome}: {caminho}")
        if existe:
            arquivos_encontrados.append(nome)
    
    if not arquivos_encontrados:
        print("\n❌ ERRO: Nenhum arquivo de entrada encontrado!")
        print("\n📝 AÇÕES NECESSÁRIAS:")
        print("1. Execute o script de coleta de dados GEE")
        print("2. Baixe os arquivos do Google Drive")
        print("3. Coloque-os na pasta:", config.DRIVE_ROOT)
        print("\nArquivos necessários:")
        print("  • covariaveis_..._samples.csv (ou .tif)")
        print("  • percentis_termicos_05_95_sjc.tif (opcional)")
    else:
        print(f"\n✓ Encontrados {len(arquivos_encontrados)} arquivo(s)")
        
        # ===== 3. EXECUTAR PIPELINE =====
        print("\n" + "="*80)
        print("🚀 INICIANDO PIPELINE COMPLETO")
        print("="*80)
        print("\nEste processo pode levar 10-30 minutos dependendo do tamanho dos dados.")
        print("Aguarde...")
        
        try:
            resultado = executar_pipeline_completo(config)
            
            print("\n" + "="*80)
            print("🎉 SUCESSO! Pipeline executado completamente.")
            print("="*80)
            
        except Exception as e:
            print("\n" + "="*80)
            print("❌ ERRO durante execução do pipeline")
            print("="*80)
            print(f"\nErro: {e}")
            print("\nVerifique:")
            print("  1. Os dados foram carregados corretamente?")
            print("  2. Há espaço suficiente no Drive?")
            print("  3. Todas as bibliotecas estão instaladas?")
            
            import traceback
            print("\nTraceback completo:")
            traceback.print_exc()
    
    print("\n" + "="*80)
    print("Script finalizado.")
    print("="*80)