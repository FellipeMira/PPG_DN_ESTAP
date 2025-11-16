"""
EXEMPLO DE USO - VISUALIZAÇÕES DE MODELOS
============================================
Este script demonstra como usar o sistema de visualizações
de forma programática para análises customizadas.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

from visualizacoes_modelos import VisualizadorModelos


def exemplo_basico():
    """Exemplo básico de uso"""
    
    print("="*80)
    print("📊 EXEMPLO: Visualizações de Modelos")
    print("="*80)
    
    # 1. Criar dados sintéticos (simula dataset de ilhas de calor)
    print("\n1. Criando dados sintéticos...")
    X, y = make_classification(
        n_samples=5000,
        n_features=18,
        n_informative=12,
        n_redundant=6,
        weights=[0.5, 0.5],  # Balanceado
        random_state=42
    )
    
    # Nomes das features (simulando índices espectrais)
    feature_names = [
        'blue', 'green', 'red', 'nir', 'swir1', 'swir2',
        'NDVI', 'EVI', 'NDWI', 'NDBI', 'NDMI', 'SAVI',
        'BSI', 'UI', 'MNDWI', 'ALBEDO', 'thermal', 'landcover'
    ]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    print(f"  ✓ Dados criados: {len(X)} amostras, {X.shape[1]} features")
    
    # 2. Treinar modelos
    print("\n2. Treinando modelos...")
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    print("  ✓ Random Forest treinado")
    
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb.fit(X_train, y_train)
    print("  ✓ Gradient Boosting treinado")
    
    modelos_dict = {
        'Random Forest': rf,
        'Gradient Boosting': gb
    }
    
    # 3. Criar visualizador
    print("\n3. Inicializando visualizador...")
    visualizador = VisualizadorModelos(
        dir_output='exemplo_visualizacoes',
        dpi=150  # Menor resolução para exemplo
    )
    
    # 4. Gerar visualizações individuais
    print("\n4. Gerando visualizações...")
    
    # Feature importance
    print("\n  📊 Feature Importance (Random Forest)...")
    visualizador.plot_feature_importance_completo(
        rf, X_test, y_test, feature_names, 
        nome_modelo='Random_Forest', top_n=15
    )
    
    # Curvas ROC e PR
    print("\n  📈 Curvas ROC e Precision-Recall...")
    visualizador.plot_curvas_roc_pr(
        modelos_dict, X_test, y_test, nome_conjunto='Exemplo'
    )
    
    # Matriz de confusão
    print("\n  📋 Matriz de Confusão (Random Forest)...")
    y_pred = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)[:, 1]
    
    visualizador.plot_matriz_confusao_detalhada(
        y_test, y_pred, y_proba,
        nome_modelo='Random_Forest',
        classes=['Não-Ilha', 'Ilha']
    )
    
    # Features por classe
    print("\n  📊 Features por Classe...")
    visualizador.plot_features_por_classe(
        X_test, y_test, feature_names, top_n=12
    )
    
    # Learning curves (amostra pequena)
    print("\n  📈 Learning Curves (pode demorar)...")
    visualizador.plot_learning_curves(
        rf, X_train[:1000], y_train[:1000], 
        nome_modelo='Random_Forest', cv=3
    )
    
    # Comparação de modelos
    print("\n  🏆 Comparação de Modelos...")
    df_metricas = pd.DataFrame([
        {
            'modelo': 'Random Forest',
            'rank': 1,
            'accuracy': rf.score(X_test, y_test),
            'auc_roc': 0.94,
            'f1_score': 0.92,
            'precision': 0.91,
            'recall': 0.93,
            'tempo_treinamento_s': 12.5
        },
        {
            'modelo': 'Gradient Boosting',
            'rank': 2,
            'accuracy': gb.score(X_test, y_test),
            'auc_roc': 0.92,
            'f1_score': 0.90,
            'precision': 0.89,
            'recall': 0.91,
            'tempo_treinamento_s': 45.2
        }
    ])
    
    visualizador.plot_comparacao_modelos(df_metricas, titulo='Comparação - Exemplo')
    
    print("\n" + "="*80)
    print("✅ EXEMPLO CONCLUÍDO!")
    print("="*80)
    print(f"\n📂 Visualizações salvas em: exemplo_visualizacoes/")
    print("\n💡 Abra as imagens para ver os resultados:")
    print("  • feature_importance_Random_Forest.png")
    print("  • curvas_roc_pr_Exemplo.png")
    print("  • matriz_confusao_Random_Forest.png")
    print("  • features_por_classe.png")
    print("  • learning_curves_Random_Forest.png")
    print("  • comparacao_modelos.png")
    
    if visualizador._shap_values is not None:
        print("  • shap_detalhado_Random_Forest.png")
    
    print("\n" + "="*80)


def exemplo_customizado():
    """Exemplo de uso customizado"""
    
    print("\n" + "="*80)
    print("🎨 EXEMPLO: Visualizações Customizadas")
    print("="*80)
    
    # Criar dados
    X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
    feature_names = [f'Feature_{i}' for i in range(10)]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    # Treinar modelo
    modelo = RandomForestClassifier(n_estimators=50, random_state=42)
    modelo.fit(X_train, y_train)
    
    # Visualizador com configurações customizadas
    vis = VisualizadorModelos(
        dir_output='custom_vis',
        figsize_default=(10, 6),  # Figuras menores
        dpi=100  # Baixa resolução
    )
    
    # Gerar apenas feature importance
    print("\n📊 Gerando feature importance customizado...")
    vis.plot_feature_importance_completo(
        modelo, X_test, y_test, feature_names,
        nome_modelo='Custom', top_n=8
    )
    
    print("\n✅ Visualização customizada gerada em: custom_vis/")


if __name__ == "__main__":
    
    import sys
    
    print("\n🎯 EXEMPLOS DE USO - VISUALIZAÇÕES")
    print("\nEscolha uma opção:")
    print("  1. Exemplo básico (completo)")
    print("  2. Exemplo customizado (rápido)")
    print("  3. Ambos")
    
    escolha = input("\nOpção (1/2/3): ").strip()
    
    if escolha == '1':
        exemplo_basico()
    elif escolha == '2':
        exemplo_customizado()
    elif escolha == '3':
        exemplo_basico()
        exemplo_customizado()
    else:
        print("\n❌ Opção inválida!")
        print("Execute novamente e escolha 1, 2 ou 3")
