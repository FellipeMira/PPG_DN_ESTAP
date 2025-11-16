"""
SCRIPT PARA GERAR VISUALIZAÇÕES DE MODELOS JÁ TREINADOS
=============================================================
Use este script quando você já treinou os modelos e quer
gerar/regenerar apenas as visualizações.

Uso:
    python3 gerar_visualizacoes.py

Requisitos:
    - Modelos treinados em modelos/
    - Métricas salvas em metricas/
    - Dados de teste disponíveis
"""

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

from visualizacoes_modelos import VisualizadorModelos, gerar_relatorio_completo


# ============================================================================
# CONFIGURAÇÃO
# ============================================================================

class Config:
    """Configuração do gerador de visualizações"""
    
    # Diretórios
    DIR_MODELOS = "modelos"
    DIR_METRICAS = "metricas"
    DIR_VISUALIZACAO = "visualizacoes"
    DIR_DADOS = "."  # Diretório com dados originais
    
    # Arquivo de dados
    COVARIAVEIS_TIF = "ilhas_calor_dataset_completo.tif"
    LIMIAR_P95_TIF = "complete_thermal_analysis.tif"
    
    # Parâmetros
    RANDOM_STATE = 123
    TEST_SIZE = 0.25
    N_AMOSTRAS = 7200
    
    # Balanceamento (deve corresponder ao usado no treinamento)
    BALANCEAR_CLASSES = True
    PERCENTUAL_MINIMO_ILHAS = 30


# ============================================================================
# FUNÇÕES
# ============================================================================

def carregar_modelos_salvos(dir_modelos):
    """
    Carrega todos os modelos salvos
    
    Returns:
        dict: {nome_modelo: modelo_carregado}
    """
    dir_path = Path(dir_modelos)
    modelos = {}
    
    print("\n📦 Carregando modelos salvos...")
    
    for arquivo in dir_path.glob("modelo_*.joblib"):
        # Extrair nome do modelo do arquivo
        # Formato: modelo_Nome_Modelo_rank1_timestamp.joblib
        nome_completo = arquivo.stem  # Remove .joblib
        partes = nome_completo.split('_')
        
        # Pegar parte do nome antes de 'rank'
        nome_modelo = []
        for parte in partes[1:]:  # Pular 'modelo'
            if parte.startswith('rank') or parte.isdigit():
                break
            nome_modelo.append(parte)
        
        nome = ' '.join(nome_modelo)
        
        try:
            modelo_data = joblib.load(arquivo)
            
            # Se for dicionário, extrair modelo real
            if isinstance(modelo_data, dict):
                if 'modelo' in modelo_data:
                    modelo = modelo_data['modelo']
                else:
                    print(f"  ⚠️  {nome}: dicionário sem chave 'modelo'")
                    continue
            else:
                modelo = modelo_data
            
            modelos[nome] = modelo
            print(f"  ✓ {nome}")
        except Exception as e:
            print(f"  ✗ {nome}: {e}")
    
    print(f"\n✓ Total de modelos carregados: {len(modelos)}")
    return modelos


def carregar_metricas(dir_metricas):
    """
    Carrega arquivo de métricas mais recente
    
    Returns:
        DataFrame com métricas
    """
    dir_path = Path(dir_metricas)
    
    print("\n📊 Carregando métricas...")
    
    # Procurar arquivo CSV mais recente
    arquivos_csv = sorted(dir_path.glob("metricas_validacao_*.csv"))
    
    if not arquivos_csv:
        print("  ⚠️  Nenhum arquivo de métricas encontrado")
        return None
    
    arquivo_mais_recente = arquivos_csv[-1]
    print(f"  ✓ Usando: {arquivo_mais_recente.name}")
    
    df = pd.read_csv(arquivo_mais_recente)
    return df


def carregar_dados_para_teste(config):
    """
    Recarrega os dados originais para gerar visualizações
    
    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
    print("\n📂 Carregando dados originais...")
    
    # Importar função de carregamento
    try:
        from pipe_modelagem import carregar_dados
        
        # Carregar dados
        X, y, df_completo, features = carregar_dados(config)
        
        # Split (mesmo seed para reproduzir split original)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y
        )
        
        print(f"  ✓ Dados carregados")
        print(f"    Treino: {len(X_train):,} | Teste: {len(X_test):,}")
        print(f"    Features: {len(features)}")
        
        return X_train, X_test, y_train, y_test, features
        
    except Exception as e:
        print(f"  ✗ Erro ao carregar dados: {e}")
        return None, None, None, None, None


def main():
    """Função principal"""
    
    print("="*80)
    print("📊 GERADOR DE VISUALIZAÇÕES - ANÁLISE DE MODELOS")
    print("="*80)
    
    config = Config()
    
    # Verificar diretórios
    if not Path(config.DIR_MODELOS).exists():
        print(f"\n❌ Diretório de modelos não encontrado: {config.DIR_MODELOS}")
        print("   Execute primeiro: python3 pipe_modelagem.py")
        return
    
    # Criar diretório de visualizações
    Path(config.DIR_VISUALIZACAO).mkdir(exist_ok=True, parents=True)
    
    # 1. Carregar modelos
    modelos_dict = carregar_modelos_salvos(config.DIR_MODELOS)
    
    if not modelos_dict:
        print("\n❌ Nenhum modelo encontrado!")
        return
    
    # 2. Carregar métricas
    df_metricas = carregar_metricas(config.DIR_METRICAS)
    
    # 3. Carregar dados
    X_train, X_test, y_train, y_test, features = carregar_dados_para_teste(config)
    
    if X_test is None:
        print("\n❌ Não foi possível carregar os dados!")
        return
    
    # 4. Criar visualizador
    print("\n" + "="*80)
    print("🎨 GERANDO VISUALIZAÇÕES")
    print("="*80)
    
    visualizador = VisualizadorModelos(
        dir_output=config.DIR_VISUALIZACAO,
        dpi=300
    )
    
    # 5. Gerar relatório completo
    try:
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
        
        print("\n" + "="*80)
        print("✅ VISUALIZAÇÕES GERADAS COM SUCESSO!")
        print("="*80)
        print(f"\n📂 Arquivos salvos em: {config.DIR_VISUALIZACAO}/")
        print("\n📊 Visualizações disponíveis:")
        
        # Listar arquivos gerados
        vis_path = Path(config.DIR_VISUALIZACAO)
        for arquivo in sorted(vis_path.glob("*.png")):
            print(f"  • {arquivo.name}")
        
        print("\n💡 Dicas:")
        print("  • Abra as imagens com visualizador de imagens")
        print("  • Use para relatórios e apresentações")
        print("  • SHAP values ajudam a explicar predições")
        print("  • Feature importance justifica escolha de features")
        
    except Exception as e:
        print("\n" + "="*80)
        print("❌ ERRO AO GERAR VISUALIZAÇÕES")
        print("="*80)
        print(f"\nErro: {e}")
        
        import traceback
        print("\nTraceback:")
        traceback.print_exc()


# ============================================================================
# SCRIPT PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    main()
