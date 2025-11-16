"""
Análise Espacial Avançada de Ilhas de Calor
Integração com Classes LULC do MapBiomas 2024

Análises:
- Padrões espaciais de ilhas de calor por classe de uso do solo
- Autocorrelação espacial (Moran's I, Geary's C)
- Análise de vizinhança e clustering espacial
- Hotspot analysis (Getis-Ord Gi*)
- Modelagem espacial considerando LULC
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Geoespacial
import rasterio
from rasterio.features import shapes
from rasterio.plot import show
import geopandas as gpd
from shapely.geometry import shape, Point, Polygon

# Análise espacial
from scipy import stats
from scipy.ndimage import label, binary_dilation, binary_erosion
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import chi2_contingency

# PySAL para estatística espacial
try:
    from libpysal.weights import Queen, Rook, KNN
    from esda.moran import Moran, Moran_Local
    from esda.getisord import G_Local
    from esda.geary import Geary
    PYSAL_AVAILABLE = True
except ImportError:
    print("⚠️  PySAL não disponível. Instale com: pip install libpysal esda")
    PYSAL_AVAILABLE = False


# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

class ConfigAnaliseEspacial:
    """Configurações para análise espacial"""
    
    DRIVE_ROOT = "/home/mira/Desktop/ESTAP"
    
    # Inputs
    DIR_PREDICOES = f"{DRIVE_ROOT}/predicoes_espaciais"
    COVARIAVEIS_TIF = f"{DRIVE_ROOT}/covariaveis_Sao_Jose_dos_Campos_verao2024.tif"
    
    # Outputs
    DIR_ANALISE = f"{DRIVE_ROOT}/analise_espacial"
    DIR_TABELAS = f"{DIR_ANALISE}/tabelas"
    DIR_MAPAS = f"{DIR_ANALISE}/mapas"
    DIR_ESTATISTICAS = f"{DIR_ANALISE}/estatisticas"
    
    # Classes LULC MapBiomas (códigos principais)
    LULC_CLASSES = {
        1: 'Floresta',
        3: 'Formação Florestal',
        4: 'Formação Savânica',
        5: 'Mangue',
        9: 'Floresta Plantada',
        11: 'Campo Alagado',
        12: 'Formação Campestre',
        15: 'Pastagem',
        18: 'Agricultura',
        21: 'Mosaico Agropecuário',
        23: 'Praia/Duna',
        24: 'Área Urbanizada',
        25: 'Outras Áreas não Vegetadas',
        26: 'Corpo D\'água',
        30: 'Mineração',
        33: 'Rio/Lago/Oceano'
    }
    
    # Classes agregadas para análise
    LULC_AGREGADO = {
        'Vegetação Densa': [1, 3, 4, 5, 9],
        'Vegetação Aberta': [11, 12],
        'Agropecuária': [15, 18, 21],
        'Urbano': [24, 25, 30],
        'Água': [26, 33],
        'Outros': [23]
    }
    
    @classmethod
    def criar_diretorios(cls):
        """Cria estrutura de diretórios"""
        for dir_path in [cls.DIR_ANALISE, cls.DIR_TABELAS, 
                        cls.DIR_MAPAS, cls.DIR_ESTATISTICAS]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)


# ============================================================================
# CLASSE PRINCIPAL
# ============================================================================

class AnalisadorEspacialIlhasCalor:
    """
    Análise espacial avançada de ilhas de calor considerando LULC
    """
    
    def __init__(self, config=None):
        self.config = config or ConfigAnaliseEspacial()
        self.config.criar_diretorios()
        self.predicoes = {}
        self.lulc = None
        self.covariaveis = {}
        
    def carregar_predicoes(self, predicao_paths):
        """
        Carrega predições espaciais
        
        Parameters:
        -----------
        predicao_paths : dict
            {'nome_modelo': 'caminho_para_raster.tif'}
        """
        print("="*80)
        print("📥 CARREGANDO PREDIÇÕES ESPACIAIS")
        print("="*80)
        
        for nome, path in predicao_paths.items():
            if not Path(path).exists():
                print(f"⚠️  Arquivo não encontrado: {path}")
                continue
            
            with rasterio.open(path) as src:
                data = src.read(1)
                self.predicoes[nome] = {
                    'data': data,
                    'meta': src.meta,
                    'transform': src.transform,
                    'crs': src.crs
                }
            
            n_ilhas = np.sum(data == 1)
            pct = (n_ilhas / data.size) * 100
            print(f"✓ {nome}: {n_ilhas:,} pixels de ilha ({pct:.2f}%)")
        
        print(f"\n✓ Total carregado: {len(self.predicoes)} predições")
        return self
    
    def carregar_lulc(self, covariaveis_path=None):
        """
        Carrega banda LULC do MapBiomas das covariáveis
        """
        print("\n" + "="*80)
        print("🗺️  CARREGANDO LULC (MapBiomas)")
        print("="*80)
        
        if covariaveis_path is None:
            covariaveis_path = self.config.COVARIAVEIS_TIF
        
        with rasterio.open(covariaveis_path) as src:
            # Buscar banda 'landcover'
            band_names = [src.descriptions[i] or f'band_{i+1}' 
                         for i in range(src.count)]
            
            if 'landcover' in band_names:
                band_idx = band_names.index('landcover') + 1
                self.lulc = src.read(band_idx)
                print(f"✓ LULC carregado (banda {band_idx})")
            else:
                print("⚠️  Banda 'landcover' não encontrada")
                print(f"   Bandas disponíveis: {band_names}")
                return self
            
            # Metadados
            self.lulc_meta = src.meta
            self.lulc_transform = src.transform
            self.lulc_crs = src.crs
        
        # Estatísticas das classes
        classes_unicas, counts = np.unique(
            self.lulc[~np.isnan(self.lulc)], 
            return_counts=True
        )
        
        print("\n📊 Classes LULC encontradas:")
        for classe, count in zip(classes_unicas, counts):
            nome = self.config.LULC_CLASSES.get(int(classe), f'Classe {int(classe)}')
            pct = (count / counts.sum()) * 100
            print(f"  {int(classe):2d} - {nome:30s}: {count:8,} pixels ({pct:5.2f}%)")
        
        return self
    
    def analisar_ilhas_por_lulc(self, nome_predicao='ensemble'):
        """
        Analisa distribuição de ilhas de calor por classe LULC
        """
        print("\n" + "="*80)
        print(f"📊 ANÁLISE: ILHAS DE CALOR POR CLASSE LULC")
        print("="*80)
        
        if nome_predicao not in self.predicoes:
            print(f"⚠️  Predição '{nome_predicao}' não encontrada")
            return None
        
        if self.lulc is None:
            print("⚠️  LULC não carregado")
            return None
        
        predicao = self.predicoes[nome_predicao]['data']
        
        # Garantir mesmas dimensões
        if predicao.shape != self.lulc.shape:
            print(f"⚠️  Dimensões incompatíveis: {predicao.shape} vs {self.lulc.shape}")
            return None
        
        # Máscara de pixels válidos
        mask_valid = ~(np.isnan(predicao) | np.isnan(self.lulc))
        
        # Criar DataFrame
        df_analise = pd.DataFrame({
            'lulc': self.lulc[mask_valid].astype(int),
            'ilha_calor': predicao[mask_valid].astype(int)
        })
        
        # Análise por classe
        resultados = []
        
        for classe in df_analise['lulc'].unique():
            subset = df_analise[df_analise['lulc'] == classe]
            
            total = len(subset)
            n_ilhas = subset['ilha_calor'].sum()
            pct_ilhas = (n_ilhas / total * 100) if total > 0 else 0
            
            nome_classe = self.config.LULC_CLASSES.get(classe, f'Classe {classe}')
            
            resultados.append({
                'Classe': classe,
                'Nome': nome_classe,
                'Total_Pixels': total,
                'Ilhas_Calor': n_ilhas,
                'Percentual_Ilhas': pct_ilhas,
                'Nao_Ilhas': total - n_ilhas,
                'Percentual_Nao_Ilhas': 100 - pct_ilhas
            })
        
        df_resultados = pd.DataFrame(resultados)
        df_resultados = df_resultados.sort_values('Percentual_Ilhas', ascending=False)
        
        print("\n📊 Distribuição de Ilhas de Calor por Classe LULC:")
        print(df_resultados.to_string(index=False))
        
        # Teste qui-quadrado
        tabela_contingencia = pd.crosstab(
            df_analise['lulc'], 
            df_analise['ilha_calor']
        )
        chi2, p_value, dof, expected = chi2_contingency(tabela_contingencia)
        
        print(f"\n📈 Teste Qui-Quadrado de Independência:")
        print(f"  χ² = {chi2:.2f}")
        print(f"  p-valor = {p_value:.6f}")
        print(f"  Graus de liberdade = {dof}")
        
        if p_value < 0.05:
            print(f"  ✓ Há associação significativa entre LULC e ilhas de calor (p < 0.05)")
        else:
            print(f"  ✗ Não há associação significativa (p ≥ 0.05)")
        
        # Salvar resultados
        output_path = f"{self.config.DIR_TABELAS}/ilhas_por_lulc_{nome_predicao}.csv"
        df_resultados.to_csv(output_path, index=False)
        print(f"\n✓ Resultados salvos: {output_path}")
        
        return df_resultados
    
    def analisar_lulc_agregado(self, nome_predicao='ensemble'):
        """
        Análise por classes LULC agregadas
        """
        print("\n" + "="*80)
        print(f"📊 ANÁLISE: CLASSES LULC AGREGADAS")
        print("="*80)
        
        if nome_predicao not in self.predicoes:
            return None
        
        if self.lulc is None:
            return None
        
        predicao = self.predicoes[nome_predicao]['data']
        mask_valid = ~(np.isnan(predicao) | np.isnan(self.lulc))
        
        # Criar mapa de classes agregadas
        lulc_agregado = np.full_like(self.lulc, np.nan)
        
        for i, (nome_grupo, classes) in enumerate(self.config.LULC_AGREGADO.items(), 1):
            mask = np.isin(self.lulc, classes)
            lulc_agregado[mask] = i
        
        # DataFrame
        df_analise = pd.DataFrame({
            'lulc_agregado': lulc_agregado[mask_valid].astype(int),
            'ilha_calor': predicao[mask_valid].astype(int)
        })
        
        # Criar mapeamento inverso
        grupo_nomes = {i: nome for i, (nome, _) in 
                      enumerate(self.config.LULC_AGREGADO.items(), 1)}
        
        # Análise
        resultados = []
        for grupo_id in df_analise['lulc_agregado'].unique():
            subset = df_analise[df_analise['lulc_agregado'] == grupo_id]
            
            total = len(subset)
            n_ilhas = subset['ilha_calor'].sum()
            pct_ilhas = (n_ilhas / total * 100) if total > 0 else 0
            
            resultados.append({
                'Grupo': grupo_nomes.get(grupo_id, f'Grupo {grupo_id}'),
                'Total_Pixels': total,
                'Ilhas_Calor': n_ilhas,
                'Percentual_Ilhas': pct_ilhas
            })
        
        df_resultados = pd.DataFrame(resultados)
        df_resultados = df_resultados.sort_values('Percentual_Ilhas', ascending=False)
        
        print("\n📊 Ilhas de Calor por Grupo LULC:")
        print(df_resultados.to_string(index=False))
        
        # Salvar
        output_path = f"{self.config.DIR_TABELAS}/ilhas_por_grupo_lulc_{nome_predicao}.csv"
        df_resultados.to_csv(output_path, index=False)
        print(f"\n✓ Resultados salvos: {output_path}")
        
        return df_resultados
    
    def calcular_metricas_espaciais(self, nome_predicao='ensemble'):
        """
        Calcula métricas espaciais das ilhas de calor
        """
        print("\n" + "="*80)
        print("📐 MÉTRICAS ESPACIAIS DE ILHAS DE CALOR")
        print("="*80)
        
        if nome_predicao not in self.predicoes:
            return None
        
        predicao = self.predicoes[nome_predicao]['data']
        
        # 1. Identificar patches (áreas conectadas)
        labeled_array, num_features = label(predicao == 1)
        
        print(f"\n🔍 Análise de Patches:")
        print(f"  Número de patches de ilha de calor: {num_features}")
        
        # 2. Características de cada patch
        patches_info = []
        for patch_id in range(1, num_features + 1):
            mask = labeled_array == patch_id
            area = np.sum(mask)
            
            # Localização do centroide
            coords = np.argwhere(mask)
            centroid = coords.mean(axis=0)
            
            patches_info.append({
                'Patch_ID': patch_id,
                'Area_Pixels': area,
                'Centroid_Row': centroid[0],
                'Centroid_Col': centroid[1]
            })
        
        df_patches = pd.DataFrame(patches_info)
        df_patches = df_patches.sort_values('Area_Pixels', ascending=False)
        
        print(f"\n📊 Estatísticas dos Patches:")
        print(f"  Área média: {df_patches['Area_Pixels'].mean():.1f} pixels")
        print(f"  Área mediana: {df_patches['Area_Pixels'].median():.1f} pixels")
        print(f"  Área máxima: {df_patches['Area_Pixels'].max():.0f} pixels")
        print(f"  Área mínima: {df_patches['Area_Pixels'].min():.0f} pixels")
        
        print(f"\n🏆 Top 10 Maiores Patches:")
        print(df_patches.head(10).to_string(index=False))
        
        # Salvar
        output_path = f"{self.config.DIR_TABELAS}/patches_ilhas_calor_{nome_predicao}.csv"
        df_patches.to_csv(output_path, index=False)
        print(f"\n✓ Dados dos patches salvos: {output_path}")
        
        return df_patches
    
    def autocorrelacao_espacial(self, nome_predicao='ensemble'):
        """
        Calcula índices de autocorrelação espacial
        """
        print("\n" + "="*80)
        print("🔬 AUTOCORRELAÇÃO ESPACIAL")
        print("="*80)
        
        if not PYSAL_AVAILABLE:
            print("⚠️  PySAL não disponível. Instale: pip install libpysal esda")
            return None
        
        if nome_predicao not in self.predicoes:
            return None
        
        predicao = self.predicoes[nome_predicao]['data']
        
        # Converter para 1D (removendo NaN)
        mask_valid = ~np.isnan(predicao)
        values = predicao[mask_valid].flatten()
        
        # Criar coordenadas dos pixels válidos
        rows, cols = np.where(mask_valid)
        coords = np.column_stack([rows, cols])
        
        # Limitar para não sobrecarregar (amostragem se necessário)
        if len(values) > 10000:
            print(f"  Amostrando {10000} de {len(values)} pixels para análise...")
            idx_sample = np.random.choice(len(values), 10000, replace=False)
            values = values[idx_sample]
            coords = coords[idx_sample]
        
        print(f"\n⚙️  Calculando matriz de pesos espaciais...")
        # Criar matriz de pesos (vizinhos k-nearest)
        w = KNN.from_array(coords, k=8)
        
        print(f"✓ Matriz de pesos criada ({len(values)} observações)")
        
        # Moran's I
        print(f"\n📊 Calculando Moran's I...")
        moran = Moran(values, w)
        
        print(f"\n📈 Índice de Moran (Global):")
        print(f"  I = {moran.I:.4f}")
        print(f"  p-valor = {moran.p_sim:.6f}")
        print(f"  z-score = {moran.z_sim:.4f}")
        
        if moran.p_sim < 0.05:
            if moran.I > 0:
                print(f"  ✓ Autocorrelação espacial POSITIVA significativa")
                print(f"    (ilhas de calor tendem a se agrupar)")
            else:
                print(f"  ✓ Autocorrelação espacial NEGATIVA significativa")
                print(f"    (ilhas de calor tendem a se dispersar)")
        else:
            print(f"  ✗ Sem autocorrelação espacial significativa")
        
        # Salvar resultados
        resultados = {
            'Metrica': ['Moran_I', 'p_valor', 'z_score'],
            'Valor': [moran.I, moran.p_sim, moran.z_sim]
        }
        df_autocorr = pd.DataFrame(resultados)
        
        output_path = f"{self.config.DIR_ESTATISTICAS}/autocorrelacao_{nome_predicao}.csv"
        df_autocorr.to_csv(output_path, index=False)
        print(f"\n✓ Resultados salvos: {output_path}")
        
        return moran
    
    def gerar_relatorio_completo(self, nome_predicao='ensemble'):
        """
        Gera relatório completo de análise espacial
        """
        print("\n" + "="*80)
        print("📋 GERANDO RELATÓRIO COMPLETO")
        print("="*80)
        
        relatorio = {
            'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'predicao': nome_predicao
        }
        
        # 1. Análise por LULC
        print("\n1️⃣  Análise por LULC...")
        df_lulc = self.analisar_ilhas_por_lulc(nome_predicao)
        relatorio['analise_lulc'] = df_lulc
        
        # 2. Análise por grupos agregados
        print("\n2️⃣  Análise por grupos LULC...")
        df_agregado = self.analisar_lulc_agregado(nome_predicao)
        relatorio['analise_agregada'] = df_agregado
        
        # 3. Métricas espaciais
        print("\n3️⃣  Métricas espaciais de patches...")
        df_patches = self.calcular_metricas_espaciais(nome_predicao)
        relatorio['patches'] = df_patches
        
        # 4. Autocorrelação
        print("\n4️⃣  Autocorrelação espacial...")
        moran = self.autocorrelacao_espacial(nome_predicao)
        relatorio['autocorrelacao'] = moran
        
        print("\n" + "="*80)
        print("✅ RELATÓRIO COMPLETO GERADO")
        print("="*80)
        
        return relatorio


# ============================================================================
# FUNÇÃO PRINCIPAL
# ============================================================================

def executar_analise_espacial_completa():
    """
    Pipeline completo de análise espacial
    """
    print("="*80)
    print("🔬 ANÁLISE ESPACIAL COMPLETA - ILHAS DE CALOR + LULC")
    print("="*80)
    
    config = ConfigAnaliseEspacial()
    
    # Instanciar analisador
    analisador = AnalisadorEspacialIlhasCalor(config)
    
    # ===== 1. CARREGAR DADOS =====
    print("\n📥 Buscando predições disponíveis...")
    
    predicoes_dir = Path(config.DIR_PREDICOES)
    predicoes_paths = {}
    
    if predicoes_dir.exists():
        for arquivo in predicoes_dir.glob("*.tif"):
            if 'ensemble' in arquivo.stem.lower():
                predicoes_paths['ensemble'] = str(arquivo)
            elif 'predicao_binaria' in arquivo.stem.lower():
                nome = arquivo.stem.split('_')[2]  # Extrai nome do modelo
                predicoes_paths[nome] = str(arquivo)
    
    if not predicoes_paths:
        print("❌ Nenhuma predição encontrada!")
        print(f"   Procurado em: {predicoes_dir}")
        return None
    
    print(f"✓ Encontradas {len(predicoes_paths)} predições")
    
    # Carregar predições
    analisador.carregar_predicoes(predicoes_paths)
    
    # Carregar LULC
    analisador.carregar_lulc()
    
    # ===== 2. ANÁLISE =====
    # Usar ensemble ou primeiro modelo disponível
    nome_principal = 'ensemble' if 'ensemble' in predicoes_paths else list(predicoes_paths.keys())[0]
    
    relatorio = analisador.gerar_relatorio_completo(nome_principal)
    
    print("\n" + "="*80)
    print("✅ ANÁLISE ESPACIAL CONCLUÍDA!")
    print("="*80)
    print(f"\n📁 Resultados salvos em: {config.DIR_ANALISE}")
    
    return analisador, relatorio


if __name__ == "__main__":
    # Executar análise
    analisador, relatorio = executar_analise_espacial_completa()
    
    print("\n" + "="*80)
    print("🎯 PRÓXIMOS PASSOS")
    print("="*80)
    print("\n1. Visualize os resultados em:")
    print("   • Tabelas CSV geradas")
    print("   • Mapas em QGIS/ArcGIS")
    print("\n2. Análises complementares possíveis:")
    print("   • Modelagem espacial (SAR, SEM, SDM)")
    print("   • Análise de hotspots (Getis-Ord Gi*)")
    print("   • Regressão geograficamente ponderada (GWR)")
    print("   • Análise de mudança temporal")
    
    print("\n" + "="*80)