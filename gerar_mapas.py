#!/usr/bin/env python3
"""
SCRIPT PARA GERAR MAPAS ELEGANTES DOS RESULTADOS
=================================================
Executa a geração de todos os mapas de forma automática
"""

import sys
from pathlib import Path
from visualizacoes_mapas import VisualizadorMapas, gerar_todos_mapas

def main():
    print("\n" + "="*80)
    print("🗺️  SISTEMA DE GERAÇÃO DE MAPAS - ILHAS DE CALOR")
    print("="*80)
    
    # Verificar se existem predições espaciais
    dir_predicoes = Path('predicoes_espaciais')
    
    if not dir_predicoes.exists():
        print("\n❌ Diretório 'predicoes_espaciais' não encontrado!")
        print("💡 Execute primeiro o pipeline de modelagem para gerar predições espaciais.")
        return 1
    
    # Buscar rasters
    rasters_prob = list(dir_predicoes.glob("probabilidade_*.tif"))
    
    if not rasters_prob:
        print("\n❌ Nenhum raster de probabilidade encontrado em 'predicoes_espaciais'!")
        print("💡 Execute o pipeline de modelagem para gerar predições espaciais.")
        return 1
    
    print(f"\n✓ Encontrados {len(rasters_prob)} rasters de probabilidade:")
    for raster in rasters_prob:
        print(f"  - {raster.name}")
    
    # Buscar LULC
    lulc_candidates = [
        'ilhas_calor_dataset_completo.tif',
        'dataset/ilhas_calor_dataset_completo.tif',
        'complete_thermal_analysis.tif'
    ]
    
    lulc_path = None
    for candidate in lulc_candidates:
        if Path(candidate).exists():
            lulc_path = candidate
            break
    
    if not lulc_path:
        print("\n❌ Raster LULC não encontrado!")
        print("💡 Procurou em:", lulc_candidates)
        return 1
    
    print(f"\n✓ Raster LULC encontrado: {lulc_path}")
    
    # Gerar mapas
    print("\n" + "-"*80)
    print("Iniciando geração de mapas...")
    print("-"*80)
    
    try:
        # Usar primeiro raster como exemplo
        viz = VisualizadorMapas(dir_output='visualizacoes/mapas')
        
        # Criar dicionário de rasters
        rasters_dict = {}
        for raster in rasters_prob:
            nome = raster.stem.replace('probabilidade_', '').replace('_', ' ')
            rasters_dict[nome] = str(raster)
        
        # 1. Mapas individuais
        print("\n📍 Gerando mapas individuais por modelo...")
        for nome, raster_path in rasters_dict.items():
            try:
                stats = viz.plot_mapa_probabilidade_lulc(
                    raster_path, lulc_path,
                    nome_modelo=nome,
                    threshold=0.5
                )
                print(f"   ✓ {nome}: {stats['pct_ilha']:.2f}% de área com ilhas de calor")
            except Exception as e:
                print(f"   ⚠️  Erro ao gerar mapa para {nome}: {e}")
                continue
        
        # 2. Comparação entre modelos
        if len(rasters_dict) > 1:
            print("\n📊 Gerando comparação entre modelos...")
            try:
                stats_comp = viz.plot_comparacao_modelos_mapas(
                    rasters_dict, lulc_path, threshold=0.5
                )
                print("   ✓ Comparação gerada com sucesso")
                for nome, stats in stats_comp.items():
                    print(f"      - {nome}: {stats['percentual']:.2f}% ilhas")
            except Exception as e:
                print(f"   ⚠️  Erro ao gerar comparação: {e}")
        
        # 3. Mapa de incerteza
        if len(rasters_dict) > 1:
            print("\n🎯 Gerando mapa de incerteza...")
            try:
                stats_unc = viz.plot_mapa_incerteza(rasters_dict, lulc_path)
                print(f"   ✓ Incerteza média: {stats_unc['high_uncertainty_pct']:.2f}% alta incerteza")
            except Exception as e:
                print(f"   ⚠️  Erro ao gerar mapa de incerteza: {e}")
        
        # 4. Mapa de risco por LULC
        print("\n🌍 Gerando mapa de risco por tipo de uso do solo...")
        try:
            primeiro_raster = list(rasters_dict.values())[0]
            primeiro_nome = list(rasters_dict.keys())[0]
            
            stats_risco = viz.plot_risco_por_lulc(
                primeiro_raster, lulc_path,
                nome_modelo=primeiro_nome
            )
            
            print("   ✓ Mapa de risco gerado com sucesso")
            print("   📊 Top 3 classes com maior risco:")
            for i, (lulc_name, prob) in enumerate(list(stats_risco['lulc_risk'].items())[:3], 1):
                print(f"      {i}. {lulc_name}: {prob:.3f}")
                
        except Exception as e:
            print(f"   ⚠️  Erro ao gerar mapa de risco: {e}")
        
        print("\n" + "="*80)
        print("✅ GERAÇÃO DE MAPAS CONCLUÍDA!")
        print("="*80)
        print(f"\n📂 Mapas salvos em: visualizacoes/mapas/")
        print("\n💡 Tipos de mapas gerados:")
        print("   1. 🗺️  Mapas de probabilidade por modelo")
        print("   2. 📊 Comparação visual entre modelos")
        print("   3. 🎯 Mapa de incerteza (consenso/discordância)")
        print("   4. 🌍 Análise de risco por uso do solo")
        print("\n✨ Mapas prontos para uso em relatórios e apresentações!")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Erro durante geração de mapas: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
