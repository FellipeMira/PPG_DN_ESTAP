"""
MÓDULO DE VISUALIZAÇÃO DE MAPAS - RESULTADOS ESPACIAIS
========================================================
Gera mapas elegantes e informativos dos resultados de predição
com LULC (Land Use Land Cover) como basemap.

Features:
- Mapas de probabilidade com hillshade
- Comparação entre modelos
- LULC como contexto
- Mapas de incerteza
- Zonas de risco
- Layouts profissionais

Autor: Sistema de Detecção de Ilhas de Calor
Data: 2025
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
import seaborn as sns
from pathlib import Path
import rasterio
from rasterio.plot import show
from rasterio.warp import calculate_default_transform, reproject, Resampling
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# PALETAS DE CORES E ESTILOS
# ============================================================================

# Paleta para LULC (MapBiomas style)
LULC_COLORS = {
    0: '#ffffff',   # Sem dados - branco
    1: '#1f8d49',   # Floresta - verde escuro
    3: '#7dc975',   # Formação Florestal - verde médio
    4: '#04381d',   # Floresta plantada - verde muito escuro
    9: '#ad5100',   # Área úmida - marrom
    10: '#519799',  # Mangue - azul esverdeado
    11: '#d6bc74',  # Área úmida não florestal - bege
    12: '#edde8e',  # Campo - amarelo claro
    15: '#d89f5c',  # Pastagem - laranja claro
    18: '#d68fe2',  # Agricultura - rosa
    21: '#9065d0',  # Mosaico agricultura/pasto - roxo
    24: '#db4d4f',  # Área urbana - vermelho
    25: '#ff99ff',  # Outras áreas não vegetadas - rosa claro
    26: '#f5b3c8',  # Afloramento rochoso - rosa pálido
    30: '#0000ff',  # Água - azul
    33: '#d5d5e5',  # Rio/lago - azul claro
}

LULC_NAMES = {
    0: 'Sem dados',
    1: 'Floresta',
    3: 'Formação Florestal',
    4: 'Floresta Plantada',
    9: 'Área Úmida',
    10: 'Mangue',
    11: 'Área Úmida Não Florestal',
    12: 'Campo',
    15: 'Pastagem',
    18: 'Agricultura',
    21: 'Mosaico Agric./Pasto',
    24: 'Área Urbana',
    25: 'Outras Não Vegetadas',
    26: 'Afloramento Rochoso',
    30: 'Água',
    33: 'Rio/Lago',
}

# Paletas para ilhas de calor
HEAT_CMAP = LinearSegmentedColormap.from_list(
    'heat_island',
    ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0', '#f7f7f7',
     '#fddbc7', '#f4a582', '#d6604d', '#b2182b', '#67001f']
)

RISK_CMAP = LinearSegmentedColormap.from_list(
    'risk',
    ['#006837', '#31a354', '#78c679', '#c2e699', '#ffffcc',
     '#fed976', '#feb24c', '#fd8d3c', '#f03b20', '#bd0026']
)


# ============================================================================
# CLASSE PRINCIPAL DE MAPAS
# ============================================================================

class VisualizadorMapas:
    """
    Classe para gerar mapas elegantes dos resultados
    """
    
    def __init__(self, dir_output='visualizacoes/mapas', dpi=300, figsize=(20, 16)):
        """
        Inicializa visualizador de mapas
        
        Args:
            dir_output: Diretório para salvar mapas
            dpi: Resolução das imagens
            figsize: Tamanho padrão das figuras
        """
        self.dir_output = Path(dir_output)
        self.dir_output.mkdir(exist_ok=True, parents=True)
        self.dpi = dpi
        self.figsize = figsize
        
        # Estilo
        plt.style.use('seaborn-v0_8-darkgrid')
        
        print(f"🗺️  Visualizador de Mapas inicializado")
        print(f"   Diretório: {self.dir_output}")
    
    # ========================================================================
    # 1. MAPA DE PROBABILIDADE COM LULC
    # ========================================================================
    
    def plot_mapa_probabilidade_lulc(self, raster_prob_path, raster_lulc_path,
                                     nome_modelo='Modelo', threshold=0.5,
                                     titulo='Mapa de Probabilidade de Ilhas de Calor'):
        """
        Plota mapa de probabilidade com LULC como basemap
        
        Args:
            raster_prob_path: Caminho para raster de probabilidade
            raster_lulc_path: Caminho para raster LULC
            nome_modelo: Nome do modelo
            threshold: Threshold para classificação binária
            titulo: Título do mapa
        """
        print(f"\n🗺️  Gerando mapa de probabilidade: {nome_modelo}")
        
        # Carregar dados
        with rasterio.open(raster_prob_path) as src_prob:
            prob_data = src_prob.read(1)
            prob_meta = src_prob.meta
            bounds = src_prob.bounds
            
        with rasterio.open(raster_lulc_path) as src_lulc:
            # BANDA 18 (índice 18, começando de 1) contém LULC/landcover
            lulc_data = src_lulc.read(18)
            # Substituir NaN por 0 para evitar erros
            lulc_data = np.nan_to_num(lulc_data, nan=0.0)
            
        # Criar figura SIMPLIFICADA (1x2 para reduzir RAM)
        fig, (ax_map, ax_stats) = plt.subplots(1, 2, figsize=(18, 8),
                                                gridspec_kw={'width_ratios': [2.5, 1]})
        
        # ===== Mapa Principal =====
        
        # Plot LULC como basemap (transparente)
        lulc_colors = [LULC_COLORS.get(i, '#cccccc') for i in range(int(lulc_data.max()) + 1)]
        lulc_cmap = ListedColormap(lulc_colors)
        
        im_lulc = ax_map.imshow(lulc_data, cmap=lulc_cmap, alpha=0.3,
                               extent=[bounds.left, bounds.right, 
                                      bounds.bottom, bounds.top])
        
        # Plot probabilidade (mascarado para valores válidos)
        prob_masked = np.ma.masked_invalid(prob_data)
        im_prob = ax_map.imshow(prob_masked, cmap=HEAT_CMAP, alpha=0.8,
                               vmin=0, vmax=1,
                               extent=[bounds.left, bounds.right,
                                      bounds.bottom, bounds.top])
        
        # Contornos de alta probabilidade (SEM labels)
        contours = ax_map.contour(prob_masked, levels=[threshold, 0.7, 0.9],
                                  colors=['yellow', 'orange', 'red'],
                                  linewidths=[1, 1.5, 2],
                                  extent=[bounds.left, bounds.right,
                                         bounds.bottom, bounds.top])
        # Labels removidos para estética mais limpa
        
        ax_map.set_title('A) Probabilidade de Ilha de Calor', 
                        fontweight='bold', fontsize=14, pad=15)
        ax_map.set_xlabel('Longitude')
        ax_map.set_ylabel('Latitude')
        ax_map.grid(True, alpha=0.3, linestyle='--')
        
        # Colorbar para probabilidade
        cbar = plt.colorbar(im_prob, ax=ax_map, fraction=0.046, pad=0.04)
        cbar.set_label('Probabilidade', rotation=270, labelpad=20, fontsize=11)
        
        
        # ===== Estatísticas =====
        ax_stats.axis('off')
        
        # Calcular estatísticas
        total_pixels = np.sum(~np.isnan(prob_data))
        ilha_pixels = np.sum(prob_data > threshold)
        pct_ilha = (ilha_pixels / total_pixels * 100) if total_pixels > 0 else 0
        
        prob_mean = np.nanmean(prob_data)
        prob_std = np.nanstd(prob_data)
        prob_max = np.nanmax(prob_data)
        
        stats_text = f"""
        ESTATÍSTICAS DO MAPA
        {'='*50}
        
        Modelo: {nome_modelo}
        Threshold: {threshold:.2f}
        
        Área Total: {total_pixels:,} pixels
        Ilhas de Calor: {ilha_pixels:,} pixels ({pct_ilha:.2f}%)
        Não-Ilhas: {total_pixels - ilha_pixels:,} pixels ({100-pct_ilha:.2f}%)
        
        Probabilidade Média: {prob_mean:.3f} ± {prob_std:.3f}
        Probabilidade Máxima: {prob_max:.3f}
        
        Legenda de Contornos:
          Amarelo: Prob ≥ {threshold} (Limiar)
          Laranja: Prob ≥ 0.7 (Alta)
          Vermelho: Prob ≥ 0.9 (Muito Alta)
        """
        
        ax_stats.text(0.05, 0.95, stats_text, transform=ax_stats.transAxes,
                     fontsize=10, verticalalignment='top',
                     family='monospace',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        
        plt.suptitle(titulo, fontsize=16, fontweight='bold', y=0.98)
        
        # Salvar
        output_path = self.dir_output / f'mapa_probabilidade_{nome_modelo}.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
        
        return {
            'total_pixels': total_pixels,
            'ilha_pixels': ilha_pixels,
            'pct_ilha': pct_ilha
        }
    
    # ========================================================================
    # 2. COMPARAÇÃO ENTRE MODELOS
    # ========================================================================
    
    def plot_comparacao_modelos_mapas(self, rasters_prob_dict, raster_lulc_path,
                                      threshold=0.5):
        """
        Compara mapas de PROBABILIDADE (contínua) de múltiplos modelos
        Removida limiarização para focar nas probabilidades
        
        Args:
            rasters_prob_dict: Dict {nome_modelo: caminho_raster}
            raster_lulc_path: Caminho para raster LULC
            threshold: Threshold apenas para estatísticas
        """
        print(f"\n🗺️  Gerando comparação entre {len(rasters_prob_dict)} modelos")
        
        n_models = len(rasters_prob_dict)
        
        # Criar figura com apenas UMA linha (probabilidades)
        fig, axes = plt.subplots(1, n_models, figsize=(7*n_models, 8))
        if n_models == 1:
            axes = [axes]
        
        # Carregar LULC - BANDA 18 contém landcover
        with rasterio.open(raster_lulc_path) as src_lulc:
            # BANDA 18 (índice 18, começando de 1) contém LULC/landcover
            lulc_data = src_lulc.read(18)
            bounds = src_lulc.bounds
            # Substituir NaN por 0
            lulc_data = np.nan_to_num(lulc_data, nan=0.0)
        
        # Criar colormap LULC
        max_lulc = int(np.nanmax(lulc_data))
        lulc_colors = [LULC_COLORS.get(i, '#cccccc') for i in range(max_lulc + 1)]
        lulc_cmap = ListedColormap(lulc_colors)
        
        stats_comparacao = {}
        
        for col, (nome, raster_path) in enumerate(rasters_prob_dict.items()):
            # Carregar probabilidade
            with rasterio.open(raster_path) as src:
                prob_data = src.read(1)
            
            # ===== Mapa de Probabilidade CONTÍNUA =====
            ax = axes[col]
            
            # LULC de fundo (mais transparente)
            ax.imshow(lulc_data, cmap=lulc_cmap, alpha=0.25,
                     extent=[bounds.left, bounds.right,
                            bounds.bottom, bounds.top],
                     interpolation='nearest')
            
            # Probabilidade (gradiente contínuo)
            prob_masked = np.ma.masked_invalid(prob_data)
            im = ax.imshow(prob_masked, cmap=HEAT_CMAP, alpha=0.85,
                          vmin=0, vmax=1,
                          extent=[bounds.left, bounds.right,
                                 bounds.bottom, bounds.top],
                          interpolation='bilinear')
            
            ax.set_title(f'{nome}\n(Probabilidade Contínua)', 
                        fontweight='bold', fontsize=13, pad=10)
            ax.set_xlabel('Longitude', fontsize=11)
            ax.set_ylabel('Latitude', fontsize=11)
            ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)
            
            # Colorbar elegante
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label('Probabilidade de Ilha de Calor', 
                          rotation=270, labelpad=20, fontsize=10)
            
            # Estatísticas (para referência)
            total = np.sum(~np.isnan(prob_data))
            prob_mean = np.nanmean(prob_data)
            prob_max = np.nanmax(prob_data)
            ilhas_est = np.sum(prob_data > threshold)
            pct_est = (ilhas_est / total * 100) if total > 0 else 0
            
            stats_comparacao[nome] = {
                'total': total,
                'prob_media': prob_mean,
                'prob_max': prob_max,
                'ilhas_estimadas': ilhas_est,
                'percentual': pct_est
            }
            
            # Box com estatísticas elegante
            stats_text = f'Prob Média: {prob_mean:.3f}\nProb Máx: {prob_max:.3f}\n~{pct_est:.1f}% > {threshold}'
            ax.text(0.02, 0.98, stats_text,
                   transform=ax.transAxes,
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round,pad=0.5', 
                           facecolor='white', edgecolor='black',
                           alpha=0.85, linewidth=1.5))
        
        plt.suptitle('Comparação de Probabilidades Entre Modelos',
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        
        # Salvar
        output_path = self.dir_output / 'comparacao_modelos_mapas.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
        
        return stats_comparacao
    
    # ========================================================================
    # 3. MAPA DE INCERTEZA
    # ========================================================================
    
    def plot_mapa_incerteza(self, rasters_prob_dict, raster_lulc_path):
        """
        Gera mapa de incerteza baseado na variância entre modelos
        
        Args:
            rasters_prob_dict: Dict {nome_modelo: caminho_raster}
            raster_lulc_path: Caminho para raster LULC
        """
        print(f"\n🗺️  Gerando mapa de incerteza")
        
        # Carregar todas as probabilidades
        prob_stack = []
        for raster_path in rasters_prob_dict.values():
            with rasterio.open(raster_path) as src:
                prob_stack.append(src.read(1))
                bounds = src.bounds
        
        prob_stack = np.array(prob_stack)
        
        # Calcular estatísticas
        prob_mean = np.nanmean(prob_stack, axis=0)
        prob_std = np.nanstd(prob_stack, axis=0)
        prob_min = np.nanmin(prob_stack, axis=0)
        prob_max = np.nanmax(prob_stack, axis=0)
        prob_range = prob_max - prob_min
        
        # Carregar LULC
        with rasterio.open(raster_lulc_path) as src:
            # BANDA 18 (índice 18, começando de 1) contém LULC/landcover
            lulc_data = src.read(18)
            # Substituir NaN por 0
            lulc_data = np.nan_to_num(lulc_data, nan=0.0)
        
        lulc_colors = [LULC_COLORS.get(i, '#cccccc') for i in range(int(np.nanmax(lulc_data)) + 1)]
        lulc_cmap = ListedColormap(lulc_colors)
        
        # Criar figura
        fig = plt.figure(figsize=(20, 14))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # ===== Probabilidade Média =====
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(lulc_data, cmap=lulc_cmap, alpha=0.3,
                  extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
        
        im1 = ax1.imshow(np.ma.masked_invalid(prob_mean), cmap=HEAT_CMAP,
                        alpha=0.8, vmin=0, vmax=1,
                        extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
        ax1.set_title('A) Probabilidade Média\n(Consenso dos Modelos)',
                     fontweight='bold', fontsize=12)
        ax1.set_xlabel('Longitude')
        ax1.set_ylabel('Latitude')
        ax1.grid(True, alpha=0.3)
        plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label='Probabilidade')
        
        # ===== Desvio Padrão (Incerteza) =====
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(lulc_data, cmap=lulc_cmap, alpha=0.3,
                  extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
        
        uncertainty_cmap = plt.cm.YlOrRd
        im2 = ax2.imshow(np.ma.masked_invalid(prob_std), cmap=uncertainty_cmap,
                        alpha=0.8, vmin=0,
                        extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
        ax2.set_title('B) Incerteza (Desvio Padrão)\n(Discordância entre Modelos)',
                     fontweight='bold', fontsize=12)
        ax2.set_xlabel('Longitude')
        ax2.set_ylabel('Latitude')
        ax2.grid(True, alpha=0.3)
        plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label='Desvio Padrão')
        
        # ===== Amplitude (Max - Min) =====
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(lulc_data, cmap=lulc_cmap, alpha=0.3,
                  extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
        
        im3 = ax3.imshow(np.ma.masked_invalid(prob_range), cmap=uncertainty_cmap,
                        alpha=0.8, vmin=0, vmax=1,
                        extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
        ax3.set_title('C) Amplitude (Máx - Mín)\n(Variação entre Modelos)',
                     fontweight='bold', fontsize=12)
        ax3.set_xlabel('Longitude')
        ax3.set_ylabel('Latitude')
        ax3.grid(True, alpha=0.3)
        plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04, label='Amplitude')
        
        # ===== Zonas de Confiança =====
        ax4 = fig.add_subplot(gs[1, :2])
        ax4.imshow(lulc_data, cmap=lulc_cmap, alpha=0.3,
                  extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
        
        # Classificar zonas de confiança
        confidence_zones = np.zeros_like(prob_mean)
        confidence_zones[(prob_mean > 0.7) & (prob_std < 0.1)] = 3  # Alta confiança - Ilha
        confidence_zones[(prob_mean > 0.5) & (prob_mean <= 0.7) & (prob_std < 0.15)] = 2  # Média - Ilha
        confidence_zones[(prob_mean < 0.3) & (prob_std < 0.1)] = 1  # Alta confiança - Não-Ilha
        confidence_zones[(prob_std >= 0.15)] = 0  # Incerto
        
        confidence_cmap = ListedColormap(['#cccccc', '#2166ac', '#fdae61', '#d73027'])
        confidence_labels = ['Incerto', 'Não-Ilha (confiável)', 
                           'Ilha (média conf.)', 'Ilha (alta conf.)']
        
        im4 = ax4.imshow(np.ma.masked_invalid(confidence_zones),
                        cmap=confidence_cmap, alpha=0.8,
                        extent=[bounds.left, bounds.right, bounds.bottom, bounds.top])
        ax4.set_title('D) Zonas de Confiança',
                     fontweight='bold', fontsize=14)
        ax4.set_xlabel('Longitude')
        ax4.set_ylabel('Latitude')
        ax4.grid(True, alpha=0.3)
        
        # Legenda de zonas
        legend_elements = [mpatches.Patch(color=confidence_cmap.colors[i], 
                                         label=confidence_labels[i])
                          for i in range(len(confidence_labels))]
        ax4.legend(handles=legend_elements, loc='upper right', 
                  framealpha=0.9, fontsize=10)
        
        # ===== Estatísticas =====
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.axis('off')
        
        # Calcular estatísticas de incerteza
        high_uncertainty = np.sum(prob_std > 0.15)
        medium_uncertainty = np.sum((prob_std > 0.1) & (prob_std <= 0.15))
        low_uncertainty = np.sum(prob_std <= 0.1)
        total_valid = np.sum(~np.isnan(prob_std))
        
        stats_text = f"""
        ANÁLISE DE INCERTEZA
        {'='*40}
        
        Total de Pixels: {total_valid:,}
        
        Baixa Incerteza (σ ≤ 0.1):
          {low_uncertainty:,} pixels
          {low_uncertainty/total_valid*100:.1f}%
        
        Média Incerteza (0.1 < σ ≤ 0.15):
          {medium_uncertainty:,} pixels
          {medium_uncertainty/total_valid*100:.1f}%
        
        Alta Incerteza (σ > 0.15):
          {high_uncertainty:,} pixels
          {high_uncertainty/total_valid*100:.1f}%
        
        Desvio Padrão Médio: {np.nanmean(prob_std):.3f}
        Desvio Padrão Máximo: {np.nanmax(prob_std):.3f}
        
        Amplitude Média: {np.nanmean(prob_range):.3f}
        Amplitude Máxima: {np.nanmax(prob_range):.3f}
        """
        
        ax5.text(0.05, 0.95, stats_text, transform=ax5.transAxes,
                fontsize=10, verticalalignment='top',
                family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('Análise de Incerteza - Ensemble de Modelos',
                    fontsize=16, fontweight='bold')
        
        # Salvar
        output_path = self.dir_output / 'mapa_incerteza.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
        
        return {
            'prob_mean': prob_mean,
            'prob_std': prob_std,
            'high_uncertainty_pct': high_uncertainty/total_valid*100
        }
    
    # ========================================================================
    # 4. MAPA DE RISCO POR LULC
    # ========================================================================
    
    def plot_risco_por_lulc(self, raster_prob_path, raster_lulc_path,
                           nome_modelo='Ensemble'):
        """
        Analisa risco de ilhas de calor por tipo de LULC
        
        Args:
            raster_prob_path: Caminho para raster de probabilidade
            raster_lulc_path: Caminho para raster LULC
            nome_modelo: Nome do modelo
        """
        print(f"\n🗺️  Gerando mapa de risco por LULC")
        
        # Carregar dados
        with rasterio.open(raster_prob_path) as src:
            prob_data = src.read(1)
            bounds = src.bounds
            
        with rasterio.open(raster_lulc_path) as src:
            # BANDA 18 (índice 18, começando de 1) contém LULC/landcover
            lulc_data = src.read(18)
            # Substituir NaN por 0
            lulc_data = np.nan_to_num(lulc_data, nan=0.0)
        
        # Criar figura
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3,
                     width_ratios=[1.5, 1])
        
        # ===== Mapa de Risco =====
        ax_map = fig.add_subplot(gs[:, 0])
        
        # Classificar risco
        risk_zones = np.zeros_like(prob_data)
        risk_zones[prob_data < 0.3] = 0  # Baixo
        risk_zones[(prob_data >= 0.3) & (prob_data < 0.5)] = 1  # Médio-Baixo
        risk_zones[(prob_data >= 0.5) & (prob_data < 0.7)] = 2  # Médio
        risk_zones[(prob_data >= 0.7) & (prob_data < 0.9)] = 3  # Alto
        risk_zones[prob_data >= 0.9] = 4  # Muito Alto
        
        risk_cmap = ListedColormap(['#1a9850', '#91cf60', '#fee08b', '#fc8d59', '#d73027'])
        risk_labels = ['Baixo', 'Médio-Baixo', 'Médio', 'Alto', 'Muito Alto']
        
        im_risk = ax_map.imshow(np.ma.masked_invalid(risk_zones),
                               cmap=risk_cmap, alpha=0.9,
                               extent=[bounds.left, bounds.right,
                                      bounds.bottom, bounds.top])
        
        ax_map.set_title('Mapa de Risco de Ilhas de Calor por Região',
                        fontweight='bold', fontsize=14, pad=15)
        ax_map.set_xlabel('Longitude', fontsize=12)
        ax_map.set_ylabel('Latitude', fontsize=12)
        ax_map.grid(True, alpha=0.3, linestyle='--')
        
        # Legenda de risco
        legend_elements = [mpatches.Patch(color=risk_cmap.colors[i], 
                                         label=f'{risk_labels[i]} Risco')
                          for i in range(len(risk_labels))]
        ax_map.legend(handles=legend_elements, loc='lower right',
                     framealpha=0.9, fontsize=11, title='Nível de Risco',
                     title_fontsize=12)
        
        # ===== Análise por LULC =====
        ax_lulc = fig.add_subplot(gs[0, 1])
        
        # Calcular probabilidade média por classe LULC
        # Filtrar apenas valores válidos (remover 0 que era NaN originalmente)
        lulc_valid = lulc_data[lulc_data > 0]
        unique_lulc = np.unique(lulc_valid) if len(lulc_valid) > 0 else []
        lulc_prob_mean = []
        lulc_names_plot = []
        lulc_colors_plot = []
        
        for lulc_id in sorted(unique_lulc):
            lulc_id = int(lulc_id)
            mask = (lulc_data == lulc_id) & (~np.isnan(prob_data))
            if np.sum(mask) > 100:  # Mínimo de pixels
                prob_mean_lulc = np.mean(prob_data[mask])
                lulc_prob_mean.append(prob_mean_lulc)
                lulc_names_plot.append(LULC_NAMES.get(lulc_id, f'Classe {lulc_id}'))
                lulc_colors_plot.append(LULC_COLORS.get(lulc_id, '#cccccc'))
        
        # Ordenar por probabilidade
        sorted_idx = np.argsort(lulc_prob_mean)[::-1]
        lulc_prob_mean = [lulc_prob_mean[i] for i in sorted_idx]
        lulc_names_plot = [lulc_names_plot[i] for i in sorted_idx]
        lulc_colors_plot = [lulc_colors_plot[i] for i in sorted_idx]
        
        # Plot barras
        bars = ax_lulc.barh(range(len(lulc_prob_mean)), lulc_prob_mean,
                           color=lulc_colors_plot, edgecolor='black', linewidth=0.5)
        ax_lulc.set_yticks(range(len(lulc_names_plot)))
        ax_lulc.set_yticklabels(lulc_names_plot, fontsize=9)
        ax_lulc.set_xlabel('Probabilidade Média de Ilha de Calor', fontsize=11)
        ax_lulc.set_title('Risco por Tipo de Uso do Solo',
                         fontweight='bold', fontsize=12)
        ax_lulc.grid(True, alpha=0.3, axis='x')
        ax_lulc.axvline(x=0.5, color='red', linestyle='--', linewidth=2,
                       label='Threshold (0.5)')
        ax_lulc.legend(fontsize=9)
        
        # Adicionar valores
        for i, (bar, val) in enumerate(zip(bars, lulc_prob_mean)):
            ax_lulc.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{val:.2f}', va='center', fontsize=8)
        
        # ===== Distribuição de Risco =====
        ax_dist = fig.add_subplot(gs[1, 1])
        
        # Contar pixels por nível de risco
        risk_counts = [np.sum(risk_zones == i) for i in range(5)]
        risk_pcts = [c / np.sum(risk_counts) * 100 for c in risk_counts]
        
        # Pizza chart
        wedges, texts, autotexts = ax_dist.pie(risk_counts, labels=risk_labels,
                                               colors=risk_cmap.colors,
                                               autopct='%1.1f%%',
                                               startangle=90)
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(10)
        
        ax_dist.set_title('Distribuição de Níveis de Risco',
                         fontweight='bold', fontsize=12)
        
        plt.suptitle(f'Análise de Risco por Uso do Solo - {nome_modelo}',
                    fontsize=16, fontweight='bold')
        
        # Salvar
        output_path = self.dir_output / f'mapa_risco_lulc_{nome_modelo}.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
        
        return {
            'lulc_risk': dict(zip(lulc_names_plot, lulc_prob_mean)),
            'risk_distribution': dict(zip(risk_labels, risk_pcts))
        }


# ============================================================================
# FUNÇÕES AUXILIARES
# ============================================================================

def gerar_todos_mapas(dir_predicoes='predicoes_espaciais',
                     raster_lulc_path='ilhas_calor_dataset_completo.tif',
                     dir_output='visualizacoes/mapas'):
    """
    Gera todos os mapas automaticamente
    
    Args:
        dir_predicoes: Diretório com predições
        raster_lulc_path: Caminho para raster LULC
        dir_output: Diretório de saída
    """
    print("\n" + "="*80)
    print("🗺️  GERANDO TODOS OS MAPAS")
    print("="*80)
    
    # Criar visualizador
    viz = VisualizadorMapas(dir_output=dir_output)
    
    # Buscar rasters de probabilidade
    predicoes_path = Path(dir_predicoes)
    rasters_prob = list(predicoes_path.glob("probabilidade_*.tif"))
    
    if not rasters_prob:
        print("❌ Nenhum raster de probabilidade encontrado!")
        return
    
    print(f"\n✓ Encontrados {len(rasters_prob)} rasters de probabilidade")
    
    # Criar dicionário de rasters
    rasters_dict = {}
    for raster_path in rasters_prob:
        # Extrair nome do modelo
        nome = raster_path.stem.replace('probabilidade_', '').replace('_', ' ')
        rasters_dict[nome] = str(raster_path)
    
    # 1. Mapa individual para cada modelo
    for nome, raster_path in rasters_dict.items():
        viz.plot_mapa_probabilidade_lulc(
            raster_path, raster_lulc_path,
            nome_modelo=nome
        )
    
    # 2. Comparação entre modelos
    if len(rasters_dict) > 1:
        viz.plot_comparacao_modelos_mapas(rasters_dict, raster_lulc_path)
        
        # 3. Mapa de incerteza
        viz.plot_mapa_incerteza(rasters_dict, raster_lulc_path)
    
    # 4. Mapa de risco por LULC (usar primeiro modelo ou média)
    primeiro_raster = list(rasters_dict.values())[0]
    viz.plot_risco_por_lulc(primeiro_raster, raster_lulc_path)
    
    print("\n" + "="*80)
    print("✅ TODOS OS MAPAS GERADOS!")
    print("="*80)
    print(f"\n📂 Arquivos salvos em: {dir_output}/")
    print("\n💡 Dica: Use os mapas em relatórios e apresentações!")


if __name__ == "__main__":
    print("Módulo de visualização de mapas carregado com sucesso!")
