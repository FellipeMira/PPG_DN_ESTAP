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
import sys
from spatial_prediction_validation import ValidadorModelosEspacial, PreditorEspacial, ConfigEspacial
from visualizacoes_modelos import VisualizadorModelos, gerar_relatorio_completo


# ============================================================================
# CONFIGURAÇÃO GLOBAL
# ============================================================================

class Config:
    """Configuração centralizada do projeto"""

    # Google Drive - ajuste se necessário
    DRIVE_ROOT = "/home/mira/Desktop/ESTAP/"

    # Arquivos de entrada
    COVARIAVEIS_TIF = "/home/mira/Desktop/ESTAP/ilhas_calor_dataset_completo.tif"
    COVARIAVEIS_CSV = "/home/mira/Desktop/ESTAP/amostras_ilhas_calor.csv"
    LIMIAR_P95_TIF  = "/home/mira/Desktop/ESTAP/complete_thermal_analysis.tif"

    # Diretórios de saída
    DIR_METRICAS = f"{DRIVE_ROOT}/metricas"
    DIR_MODELOS = f"{DRIVE_ROOT}/modelos"
    DIR_PREDICOES = f"{DRIVE_ROOT}/predicoes_espaciais"
    DIR_ANALISE = f"{DRIVE_ROOT}/analise_espacial"
    DIR_VISUALIZACAO = f"{DRIVE_ROOT}/visualizacoes"

    # Parâmetros
    N_MELHORES_MODELOS = 3
    RANDOM_STATE = 123
    TEST_SIZE = 0.2
    N_AMOSTRAS = 15000  # Número de amostras para treinamento
    
    # Balanceamento de classes
    BALANCEAR_CLASSES = True  # True = balanceia para 50/50, False = mantém proporção original
    PERCENTUAL_MINIMO_ILHAS = 10  # Se BALANCEAR_CLASSES=False, garante no mínimo X% de ilhas


# ============================================================================
# FUNÇÃO 1: CARREGAR E PREPARAR DADOS
# ============================================================================

def carregar_dados(config):
    """
    Carrega covariáveis e cria variável resposta a partir dos rasters
    """
    print("="*80)
    print("📂 ETAPA 1: CARREGAMENTO E PREPARAÇÃO DE DADOS")
    print("="*80)

    # Verificar arquivos necessários
    if not Path(config.COVARIAVEIS_TIF).exists():
        raise FileNotFoundError(f"Arquivo de covariáveis não encontrado: {config.COVARIAVEIS_TIF}")
    
    if not Path(config.LIMIAR_P95_TIF).exists():
        raise FileNotFoundError(f"Arquivo de limiar P95 não encontrado: {config.LIMIAR_P95_TIF}")

    # ===== CARREGAR RASTER DE COVARIÁVEIS =====
    print(f"\n🗺️  Carregando raster de covariáveis: {config.COVARIAVEIS_TIF}")
    with rasterio.open(config.COVARIAVEIS_TIF) as src:
        covariaveis_data = src.read()
        band_names = [src.descriptions[i] or f'band_{i+1}' for i in range(src.count)]
        shape_original = src.shape
        
    print(f"  ✓ Dimensões: {covariaveis_data.shape}")
    print(f"  ✓ Bandas: {len(band_names)}")
    
    # Encontrar banda thermal
    thermal_idx = None
    for i, name in enumerate(band_names):
        if name == 'thermal':
            thermal_idx = i
            print(f"  ✓ Banda 'thermal' encontrada: índice {i+1}")
            break
    
    if thermal_idx is None:
        raise ValueError("Banda 'thermal' não encontrada no raster de covariáveis!")

    # ===== CARREGAR RASTER DE LIMIAR P95 =====
    print(f"\n🔥 Carregando limiar P95: {config.LIMIAR_P95_TIF}")
    with rasterio.open(config.LIMIAR_P95_TIF) as src:
        # Banda 8 contém o percentil 95
        p95_data = src.read(17)
        
    print(f"  ✓ Dimensões P95: {p95_data.shape}")
    
    # Verificar compatibilidade de dimensões
    if p95_data.shape != shape_original:
        raise ValueError(
            f"Dimensões incompatíveis!\n"
            f"  Covariáveis: {shape_original}\n"
            f"  P95: {p95_data.shape}"
        )

    # ===== CRIAR VARIÁVEL RESPOSTA PIXEL A PIXEL =====
    print("\n🔥 Criando variável resposta (ilha_calor)...")
    print("  Comparando thermal > P95 pixel a pixel...")
    
    thermal_data = covariaveis_data[thermal_idx]

    # Criar máscara de ilhas de calor: thermal >= P95
    ilha_calor_raster = (thermal_data >= p95_data).astype(int)
    
    # Estatísticas antes de amostragem
    total_pixels = ilha_calor_raster.size
    pixels_validos = np.sum(~np.isnan(thermal_data) & ~np.isnan(p95_data))
    n_ilhas_total = np.sum(ilha_calor_raster[~np.isnan(thermal_data) & ~np.isnan(p95_data)])
    pct_ilhas_total = (n_ilhas_total / pixels_validos) * 100 if pixels_validos > 0 else 0
    
    print(f"\n📊 Estatísticas do raster completo:")
    print(f"  Total de pixels: {total_pixels:,}")
    print(f"  Pixels válidos: {pixels_validos:,}")
    print(f"  Ilhas de calor: {n_ilhas_total:,} ({pct_ilhas_total:.2f}%)")
    print(f"  Não-ilhas: {pixels_validos - n_ilhas_total:,} ({100-pct_ilhas_total:.2f}%)")

    # ===== AMOSTRAGEM ESTRATIFICADA =====
    print(f"\n🎲 Realizando amostragem estratificada ({config.N_AMOSTRAS:,} amostras)...")
    
    # Flatten todos os dados
    n_bands = covariaveis_data.shape[0]
    n_pixels = covariaveis_data.shape[1] * covariaveis_data.shape[2]
    
    # Criar DataFrame com todos os pixels
    df_dict = {}
    for i, name in enumerate(band_names):
        df_dict[name] = covariaveis_data[i].flatten()
    
    df_dict['ilha_calor'] = ilha_calor_raster.flatten()
    df_dict['p95_threshold'] = p95_data.flatten()
    
    df_full = pd.DataFrame(df_dict)
    
    # Remover pixels inválidos (NaN)
    mask_valid = ~(df_full.isnull().any(axis=1) | 
                   np.isinf(df_full).any(axis=1))
    df_full = df_full[mask_valid].reset_index(drop=True)
    
    print(f"  ✓ Pixels válidos após limpeza: {len(df_full):,}")
    
    # Amostragem estratificada com balanceamento
    n_amostras_total = config.N_AMOSTRAS
    n_ilhas = int(df_full['ilha_calor'].sum())
    n_nao_ilhas = len(df_full) - n_ilhas
    
    pct_ilhas_original = (n_ilhas / len(df_full)) * 100
    
    print(f"\n📊 Estratégia de amostragem:")
    print(f"  Proporção original: {pct_ilhas_original:.2f}% ilhas")
    
    if config.BALANCEAR_CLASSES:
        # Opção 1: Balanceamento 50/50
        print(f"  ⚖️  Modo: BALANCEAMENTO 50/50")
        n_amostras_ilhas = n_amostras_total // 2
        n_amostras_nao_ilhas = n_amostras_total - n_amostras_ilhas
        
        # Verificar se há ilhas suficientes
        if n_amostras_ilhas > n_ilhas:
            print(f"  ⚠️  Não há ilhas suficientes para 50/50!")
            print(f"     Ilhas disponíveis: {n_ilhas:,}")
            print(f"     Usando oversampling (com repetição)...")
            # Usar todas as ilhas e fazer oversampling com repetição
            n_amostras_ilhas = n_ilhas
            # Ajustar não-ilhas para manter proporção próxima
            n_amostras_nao_ilhas = n_ilhas  # 50/50 com todas as ilhas
        
    else:
        # Opção 2: Manter proporção, mas garantir mínimo de ilhas
        print(f"  📊 Modo: PROPORÇÃO AJUSTADA (mínimo {config.PERCENTUAL_MINIMO_ILHAS}% ilhas)")
        
        pct_ilhas_desejado = max(pct_ilhas_original, config.PERCENTUAL_MINIMO_ILHAS)
        n_amostras_ilhas = int(n_amostras_total * (pct_ilhas_desejado / 100))
        n_amostras_nao_ilhas = n_amostras_total - n_amostras_ilhas
        
        # Verificar disponibilidade
        if n_amostras_ilhas > n_ilhas:
            print(f"  ⚠️  Ajustando: apenas {n_ilhas:,} ilhas disponíveis")
            n_amostras_ilhas = n_ilhas
            n_amostras_nao_ilhas = n_amostras_total - n_ilhas
    
    # Garantir limites
    n_amostras_ilhas = min(n_amostras_ilhas, n_ilhas)
    n_amostras_nao_ilhas = min(n_amostras_nao_ilhas, n_nao_ilhas)
    
    print(f"\n  Amostragem final:")
    print(f"    • Ilhas: {n_amostras_ilhas:,} de {n_ilhas:,} disponíveis " +
          f"({n_amostras_ilhas/(n_amostras_ilhas+n_amostras_nao_ilhas)*100:.1f}%)")
    print(f"    • Não-ilhas: {n_amostras_nao_ilhas:,} de {n_nao_ilhas:,} disponíveis " +
          f"({n_amostras_nao_ilhas/(n_amostras_ilhas+n_amostras_nao_ilhas)*100:.1f}%)")
    
    # Amostrar
    df_ilhas = df_full[df_full['ilha_calor'] == 1].sample(
        n=n_amostras_ilhas, 
        random_state=config.RANDOM_STATE,
        replace=(n_amostras_ilhas > n_ilhas)  # Permite repetição se necessário
    )
    df_nao_ilhas = df_full[df_full['ilha_calor'] == 0].sample(
        n=n_amostras_nao_ilhas, 
        random_state=config.RANDOM_STATE
    )
    
    # Combinar
    df = pd.concat([df_ilhas, df_nao_ilhas], ignore_index=True)
    df = df.sample(frac=1, random_state=config.RANDOM_STATE).reset_index(drop=True)  # Embaralhar
    
    print(f"\n✓ Dataset final: {len(df):,} amostras")
    
    # Estatísticas finais
    y = df['ilha_calor']
    n_ilhas_final = y.sum()
    pct_ilhas_final = (n_ilhas_final / len(y)) * 100
    
    print(f"\n📊 Distribuição da variável resposta (amostra):")
    print(f"  Não-ilha (0): {len(y) - n_ilhas_final:,} ({100-pct_ilhas_final:.2f}%)")
    print(f"  Ilha (1):     {n_ilhas_final:,} ({pct_ilhas_final:.2f}%)")

    # ===== SELECIONAR FEATURES =====
    print("\n⚙️  Selecionando features para modelagem...")

    # Features a EXCLUIR
    excluir = ['ilha_calor', 'thermal', 'p95_threshold', 'threshold_p95', 
               'pixel_id', 'pixel_row', 'pixel_col', '.geo']

    # Selecionar features numéricas
    features = [col for col in df.columns
               if col not in excluir and
               not any(ex in col for ex in excluir) and
               df[col].dtype in ['float64', 'int64', 'float32', 'int32']]

    X = df[features].copy()

    print(f"✓ Features selecionadas: {len(features)}")
    for f in features:
        print(f"  • {f}")

    # Limpar dados (verificação adicional)
    print("\n🧹 Limpeza final...")
    
    mask_finite = ~(X.isin([np.inf, -np.inf]).any(axis=1))
    X = X[mask_finite]
    y = y[mask_finite]

    print(f"✓ Dados finais: {len(X):,} amostras válidas")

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
    
    # ===== ETAPA 3.5: VISUALIZAÇÕES E ANÁLISES =====
    print("\n" + "="*80)
    print("📊 ETAPA 3.5: GERAÇÃO DE VISUALIZAÇÕES E ANÁLISES")
    print("="*80)
    
    try:
        # Criar visualizador
        visualizador = VisualizadorModelos(
            dir_output=config.DIR_VISUALIZACAO,
            dpi=300
        )
        
        # Obter modelos treinados e métricas
        df_metricas = validador.obter_df_metricas()
        modelos_info = validador.selecionar_melhores_modelos(n=config.N_MELHORES_MODELOS)
        
        # Criar dict de modelos para visualização
        modelos_dict = {}
        for info in modelos_info:
            nome = info['nome']
            modelo = validador.resultados[nome]['modelo_treinado']
            modelos_dict[nome] = modelo
        
        # Gerar relatório completo
        gerar_relatorio_completo(
            visualizador=visualizador,
            modelos_dict=modelos_dict,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            feature_names=features,
            df_metricas=df_metricas
        )
        
        print("\n✓ Visualizações geradas com sucesso!")
        print(f"  Diretório: {config.DIR_VISUALIZACAO}")
        
    except Exception as e:
        print(f"\n⚠️  Erro ao gerar visualizações: {e}")
        print("   Continuando pipeline...")
        import traceback
        traceback.print_exc()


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