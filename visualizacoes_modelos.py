"""
MÓDULO DE VISUALIZAÇÕES E ANÁLISE DE MODELOS
==================================================
Gera visualizações completas para justificar escolhas de modelos e features:
- Feature Importance (múltiplos métodos)
- SHAP Values e análises
- Comparação entre modelos
- Curvas ROC, Precision-Recall, Learning Curves
- Matriz de confusão detalhada
- Análise de erros
- Importância por classe

Autor: Sistema de Detecção de Ilhas de Calor
Data: 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import learning_curve

# Visualizações
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# SHAP para interpretabilidade
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️  SHAP não disponível. Instale com: pip install shap")


# ============================================================================
# CLASSE PRINCIPAL DE VISUALIZAÇÕES
# ============================================================================

class VisualizadorModelos:
    """
    Classe para gerar todas as visualizações de análise de modelos
    """
    
    def __init__(self, dir_output='visualizacoes', figsize_default=(12, 8), dpi=300):
        """
        Inicializa visualizador
        
        Args:
            dir_output: Diretório para salvar figuras
            figsize_default: Tamanho padrão das figuras
            dpi: Resolução das imagens
        """
        self.dir_output = Path(dir_output)
        self.dir_output.mkdir(exist_ok=True, parents=True)
        self.figsize_default = figsize_default
        self.dpi = dpi
        
        # Estilo
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        print(f"📊 Visualizador inicializado")
        print(f"   Diretório: {self.dir_output}")
        print(f"   SHAP disponível: {SHAP_AVAILABLE}")
    
    # ========================================================================
    # 1. FEATURE IMPORTANCE - MÚLTIPLOS MÉTODOS
    # ========================================================================
    
    def plot_feature_importance_completo(self, modelo, X_test, y_test, feature_names, 
                                        nome_modelo='Modelo', top_n=20):
        """
        Plota feature importance usando múltiplos métodos:
        1. Feature importance nativa do modelo
        2. Permutation importance
        3. SHAP values (se disponível)
        
        Args:
            modelo: Modelo treinado
            X_test: Features de teste
            y_test: Target de teste
            feature_names: Nomes das features
            nome_modelo: Nome do modelo
            top_n: Número de features a exibir
        """
        print(f"\n📊 Gerando análise de feature importance: {nome_modelo}")
        
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # ===== 1. Feature Importance Nativa =====
        if hasattr(modelo, 'feature_importances_'):
            ax1 = fig.add_subplot(gs[0, 0])
            importances = modelo.feature_importances_
            indices = np.argsort(importances)[-top_n:]
            
            ax1.barh(range(len(indices)), importances[indices], color='steelblue')
            ax1.set_yticks(range(len(indices)))
            ax1.set_yticklabels([feature_names[i] for i in indices])
            ax1.set_xlabel('Importância')
            ax1.set_title('1. Feature Importance (Nativa)', fontweight='bold')
            ax1.grid(True, alpha=0.3)
        
        # ===== 2. Permutation Importance =====
        ax2 = fig.add_subplot(gs[0, 1])
        print("   Calculando permutation importance...")
        perm_importance = permutation_importance(
            modelo, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
        )
        perm_indices = np.argsort(perm_importance.importances_mean)[-top_n:]
        
        ax2.barh(range(len(perm_indices)), 
                perm_importance.importances_mean[perm_indices], 
                xerr=perm_importance.importances_std[perm_indices],
                color='coral')
        ax2.set_yticks(range(len(perm_indices)))
        ax2.set_yticklabels([feature_names[i] for i in perm_indices])
        ax2.set_xlabel('Importância')
        ax2.set_title('2. Permutation Importance', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # ===== 3. SHAP Summary Plot =====
        if SHAP_AVAILABLE:
            ax3 = fig.add_subplot(gs[0, 2])
            print("   Calculando SHAP values...")
            
            try:
                # Usar TreeExplainer para modelos baseados em árvores
                if hasattr(modelo, 'estimators_'):
                    explainer = shap.TreeExplainer(modelo)
                else:
                    # Sample para modelos mais lentos
                    X_sample = X_test[:min(1000, len(X_test))]
                    explainer = shap.Explainer(modelo.predict, X_sample)
                
                # Calcular SHAP values
                X_shap = X_test[:min(500, len(X_test))]  # Limitar para performance
                shap_values = explainer.shap_values(X_shap)
                
                # Se for binário, pegar apenas classe positiva
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]
                
                # Calcular importância média absoluta
                shap_importance = np.abs(shap_values).mean(axis=0)
                shap_indices = np.argsort(shap_importance)[-top_n:]
                
                ax3.barh(range(len(shap_indices)), shap_importance[shap_indices], 
                        color='lightgreen')
                ax3.set_yticks(range(len(shap_indices)))
                ax3.set_yticklabels([feature_names[i] for i in shap_indices])
                ax3.set_xlabel('|SHAP value| médio')
                ax3.set_title('3. SHAP Importance', fontweight='bold')
                ax3.grid(True, alpha=0.3)
                
                # Guardar SHAP values para plots detalhados
                self._shap_values = shap_values
                self._shap_X = X_shap
                self._shap_explainer = explainer
                
            except Exception as e:
                ax3.text(0.5, 0.5, f'Erro ao calcular SHAP:\n{str(e)}', 
                        ha='center', va='center')
                ax3.set_title('3. SHAP Importance (Erro)', fontweight='bold')
        
        # ===== 4. Comparação dos 3 métodos =====
        ax4 = fig.add_subplot(gs[1, :])
        
        # Criar DataFrame comparativo
        comparison_data = []
        
        if hasattr(modelo, 'feature_importances_'):
            for i, name in enumerate(feature_names):
                comparison_data.append({
                    'Feature': name,
                    'Método': 'Nativa',
                    'Importância': modelo.feature_importances_[i]
                })
        
        for i, name in enumerate(feature_names):
            comparison_data.append({
                'Feature': name,
                'Método': 'Permutation',
                'Importância': perm_importance.importances_mean[i]
            })
        
        if SHAP_AVAILABLE and hasattr(self, '_shap_values'):
            for i, name in enumerate(feature_names):
                comparison_data.append({
                    'Feature': name,
                    'Método': 'SHAP',
                    'Importância': np.abs(self._shap_values[:, i]).mean()
                })
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # Normalizar importâncias por método
        for metodo in df_comparison['Método'].unique():
            mask = df_comparison['Método'] == metodo
            max_val = df_comparison.loc[mask, 'Importância'].max()
            if max_val > 0:
                df_comparison.loc[mask, 'Importância'] /= max_val
        
        # Top features pela média dos métodos
        df_mean = df_comparison.groupby('Feature')['Importância'].mean().sort_values(ascending=False)
        top_features = df_mean.head(top_n).index
        
        df_plot = df_comparison[df_comparison['Feature'].isin(top_features)]
        df_pivot = df_plot.pivot(index='Feature', columns='Método', values='Importância')
        df_pivot = df_pivot.loc[top_features]
        
        df_pivot.plot(kind='barh', ax=ax4, width=0.8)
        ax4.set_xlabel('Importância Normalizada')
        ax4.set_title('4. Comparação dos Métodos (Top Features)', fontweight='bold', fontsize=12)
        ax4.legend(title='Método', loc='lower right')
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle(f'Análise de Feature Importance - {nome_modelo}', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        # Salvar
        output_path = self.dir_output / f'feature_importance_{nome_modelo}.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
        
        return df_comparison
    
    # ========================================================================
    # 2. SHAP ANÁLISES DETALHADAS
    # ========================================================================
    
    def plot_shap_detalhado(self, feature_names, nome_modelo='Modelo', max_display=20):
        """
        Gera visualizações SHAP detalhadas
        """
        if not SHAP_AVAILABLE or not hasattr(self, '_shap_values'):
            print("⚠️  SHAP values não disponíveis")
            return
        
        print(f"\n📊 Gerando análises SHAP detalhadas: {nome_modelo}")
        
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        # ===== 1. Summary Plot (Beeswarm) =====
        ax1 = fig.add_subplot(gs[0, 0])
        plt.sca(ax1)
        shap.summary_plot(self._shap_values, self._shap_X, 
                         feature_names=feature_names,
                         max_display=max_display, show=False)
        ax1.set_title('1. SHAP Summary (Distribuição de Impacto)', fontweight='bold')
        
        # ===== 2. Summary Plot (Bar) =====
        ax2 = fig.add_subplot(gs[0, 1])
        plt.sca(ax2)
        shap.summary_plot(self._shap_values, self._shap_X, 
                         feature_names=feature_names,
                         plot_type='bar', max_display=max_display, show=False)
        ax2.set_title('2. SHAP Importance (Valores Médios)', fontweight='bold')
        
        # ===== 3. Dependence Plot (top feature) =====
        ax3 = fig.add_subplot(gs[1, 0])
        plt.sca(ax3)
        top_feature_idx = np.abs(self._shap_values).mean(axis=0).argmax()
        shap.dependence_plot(top_feature_idx, self._shap_values, self._shap_X,
                           feature_names=feature_names, show=False, ax=ax3)
        ax3.set_title(f'3. Dependence Plot: {feature_names[top_feature_idx]}', 
                     fontweight='bold')
        
        # ===== 4. Force Plot (amostra) =====
        ax4 = fig.add_subplot(gs[1, 1])
        
        # Selecionar uma predição interessante
        idx_sample = np.argmax(np.abs(self._shap_values.sum(axis=1)))
        
        # Obter expected_value corretamente
        if isinstance(self._shap_explainer.expected_value, np.ndarray):
            if len(self._shap_explainer.expected_value) > 1:
                expected_val = self._shap_explainer.expected_value[1]
            else:
                expected_val = self._shap_explainer.expected_value[0]
        else:
            expected_val = self._shap_explainer.expected_value
        
        # Criar force plot como imagem
        try:
            force_plot = shap.force_plot(
                expected_val,
                self._shap_values[idx_sample],
                self._shap_X[idx_sample],
                feature_names=feature_names,
                matplotlib=True, show=False
            )
            ax4.set_title('4. Force Plot (Exemplo de Predição)', fontweight='bold')
        except Exception as e:
            ax4.text(0.5, 0.5, f'Force plot não disponível:\n{str(e)[:50]}',
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('4. Force Plot (Indisponível)', fontweight='bold')
            ax4.axis('off')
        
        plt.suptitle(f'Análise SHAP Detalhada - {nome_modelo}', 
                    fontsize=16, fontweight='bold')
        
        # Salvar
        output_path = self.dir_output / f'shap_detalhado_{nome_modelo}.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
    
    # ========================================================================
    # 3. COMPARAÇÃO ENTRE MODELOS
    # ========================================================================
    
    def plot_comparacao_modelos(self, df_metricas, titulo='Comparação de Modelos'):
        """
        Compara performance de múltiplos modelos
        
        Args:
            df_metricas: DataFrame com métricas dos modelos
        """
        print(f"\n📊 Gerando comparação entre modelos")
        
        # Normalizar nomes de colunas (case-insensitive)
        df_metricas = df_metricas.copy()
        df_metricas.columns = df_metricas.columns.str.lower()
        
        # Mapear nomes de colunas possíveis
        col_mapping = {
            'rank': 'rank',
            'modelo': 'modelo',
            'accuracy_test': 'accuracy',
            'roc_auc_test': 'auc_roc',
            'f1_test': 'f1_score',
            'precision_test': 'precision',
            'recall_test': 'recall'
        }
        
        # Renomear colunas se necessário
        for old_name, new_name in col_mapping.items():
            if old_name in df_metricas.columns and new_name != old_name:
                df_metricas[new_name] = df_metricas[old_name]
        
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Métricas principais
        metricas_plot = ['accuracy', 'auc_roc', 'f1_score', 'precision', 'recall']
        metricas_labels = ['Acurácia', 'AUC-ROC', 'F1-Score', 'Precisão', 'Recall']
        
        # ===== 1. Comparação Geral (Radar Chart) =====
        ax1 = fig.add_subplot(gs[0, 0], projection='polar')
        
        angles = np.linspace(0, 2 * np.pi, len(metricas_plot), endpoint=False).tolist()
        angles += angles[:1]
        
        for idx, row in df_metricas.iterrows():
            values = [row.get(m, 0) for m in metricas_plot]
            values += values[:1]
            ax1.plot(angles, values, 'o-', linewidth=2, label=row['modelo'])
            ax1.fill(angles, values, alpha=0.15)
        
        ax1.set_xticks(angles[:-1])
        ax1.set_xticklabels(metricas_labels)
        ax1.set_ylim(0, 1)
        ax1.set_title('1. Radar de Métricas', fontweight='bold', pad=20)
        ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax1.grid(True)
        
        # ===== 2. Barras por Métrica =====
        ax2 = fig.add_subplot(gs[0, 1:])
        
        x = np.arange(len(df_metricas))
        width = 0.15
        
        for i, (metrica, label) in enumerate(zip(metricas_plot, metricas_labels)):
            values = df_metricas[metrica].values if metrica in df_metricas.columns else [0] * len(df_metricas)
            ax2.bar(x + i*width, values, width, label=label)
        
        ax2.set_xlabel('Modelo')
        ax2.set_ylabel('Score')
        ax2.set_title('2. Comparação por Métrica', fontweight='bold')
        ax2.set_xticks(x + width * 2)
        ax2.set_xticklabels(df_metricas['modelo'], rotation=45, ha='right')
        ax2.legend(loc='lower right')
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim(0, 1.1)
        
        # ===== 3. Tempo de Treinamento =====
        ax3 = fig.add_subplot(gs[1, 0])
        
        if 'tempo_treinamento_s' in df_metricas.columns:
            tempos = df_metricas['tempo_treinamento_s'].values
            cores = plt.cm.RdYlGn_r(tempos / tempos.max())
            
            bars = ax3.barh(df_metricas['modelo'], tempos, color=cores)
            ax3.set_xlabel('Tempo (segundos)')
            ax3.set_title('3. Tempo de Treinamento', fontweight='bold')
            ax3.grid(True, alpha=0.3, axis='x')
            
            # Adicionar valores
            for bar, tempo in zip(bars, tempos):
                width = bar.get_width()
                ax3.text(width, bar.get_y() + bar.get_height()/2, 
                        f'{tempo:.2f}s', ha='left', va='center', fontsize=9)
        
        # ===== 4. Ranking Geral =====
        ax4 = fig.add_subplot(gs[1, 1])
        
        if 'rank' in df_metricas.columns:
            df_sorted = df_metricas.sort_values('rank')
            cores_rank = plt.cm.RdYlGn(1 - (df_sorted['rank'].values - 1) / (len(df_sorted) - 1))
            
            ax4.barh(df_sorted['modelo'], 
                    len(df_sorted) + 1 - df_sorted['rank'], 
                    color=cores_rank)
            ax4.set_xlabel('Score (invertido)')
            ax4.set_title('4. Ranking Geral', fontweight='bold')
            ax4.invert_yaxis()
            ax4.grid(True, alpha=0.3, axis='x')
            
            # Adicionar ranks
            for i, (idx, row) in enumerate(df_sorted.iterrows()):
                ax4.text(len(df_sorted) + 1 - row['rank'], i, 
                        f"#{int(row['rank'])}", ha='left', va='center', 
                        fontweight='bold', fontsize=10)
        
        # ===== 5. Tabela de Métricas =====
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.axis('tight')
        ax5.axis('off')
        
        # Selecionar colunas relevantes
        cols_tabela = ['modelo', 'rank', 'auc_roc', 'f1_score', 'accuracy']
        if all(c in df_metricas.columns for c in cols_tabela):
            df_tabela = df_metricas[cols_tabela].copy()
            df_tabela = df_tabela.sort_values('rank')
            
            # Formatar valores
            for col in ['auc_roc', 'f1_score', 'accuracy']:
                df_tabela[col] = df_tabela[col].apply(lambda x: f'{x:.4f}')
            
            df_tabela['rank'] = df_tabela['rank'].astype(int)
            
            # Renomear colunas
            df_tabela.columns = ['Modelo', 'Rank', 'AUC-ROC', 'F1', 'Acc']
            
            table = ax5.table(cellText=df_tabela.values,
                            colLabels=df_tabela.columns,
                            cellLoc='center',
                            loc='center',
                            bbox=[0, 0, 1, 1])
            
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1, 2)
            
            # Colorir header
            for i in range(len(df_tabela.columns)):
                table[(0, i)].set_facecolor('#4CAF50')
                table[(0, i)].set_text_props(weight='bold', color='white')
            
            ax5.set_title('5. Resumo Quantitativo', fontweight='bold', pad=10)
        
        plt.suptitle(titulo, fontsize=16, fontweight='bold')
        
        # Salvar
        output_path = self.dir_output / 'comparacao_modelos.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
    
    # ========================================================================
    # 4. CURVAS ROC E PRECISION-RECALL
    # ========================================================================
    
    def plot_curvas_roc_pr(self, modelos_dict, X_test, y_test, nome_conjunto='Modelos'):
        """
        Plota curvas ROC e Precision-Recall para múltiplos modelos
        
        Args:
            modelos_dict: Dict {nome_modelo: modelo_treinado}
            X_test: Features de teste
            y_test: Target de teste
        """
        print(f"\n📊 Gerando curvas ROC e Precision-Recall")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        cores = plt.cm.tab10(np.linspace(0, 1, len(modelos_dict)))
        
        for (nome, modelo), cor in zip(modelos_dict.items(), cores):
            # Obter probabilidades
            if hasattr(modelo, 'predict_proba'):
                y_proba = modelo.predict_proba(X_test)[:, 1]
            else:
                y_proba = modelo.decision_function(X_test)
            
            # ===== Curva ROC =====
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            
            ax1.plot(fpr, tpr, color=cor, lw=2, 
                    label=f'{nome} (AUC = {roc_auc:.3f})')
            
            # ===== Curva Precision-Recall =====
            precision, recall, _ = precision_recall_curve(y_test, y_proba)
            avg_precision = average_precision_score(y_test, y_proba)
            
            ax2.plot(recall, precision, color=cor, lw=2,
                    label=f'{nome} (AP = {avg_precision:.3f})')
        
        # Configurar ROC
        ax1.plot([0, 1], [0, 1], 'k--', lw=1, label='Baseline (AUC = 0.500)')
        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('Curva ROC', fontweight='bold', fontsize=12)
        ax1.legend(loc='lower right', fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # Configurar PR
        baseline_pr = y_test.sum() / len(y_test)
        ax2.axhline(y=baseline_pr, color='k', linestyle='--', lw=1,
                   label=f'Baseline (AP = {baseline_pr:.3f})')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Curva Precision-Recall', fontweight='bold', fontsize=12)
        ax2.legend(loc='best', fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(f'Análise de Discriminação - {nome_conjunto}', 
                    fontsize=14, fontweight='bold')
        
        # Salvar
        output_path = self.dir_output / f'curvas_roc_pr_{nome_conjunto}.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
    
    # ========================================================================
    # 5. MATRIZ DE CONFUSÃO DETALHADA
    # ========================================================================
    
    def plot_matriz_confusao_detalhada(self, y_true, y_pred, y_proba=None,
                                       nome_modelo='Modelo', 
                                       classes=['Não-Ilha', 'Ilha']):
        """
        Matriz de confusão com estatísticas detalhadas
        """
        print(f"\n📊 Gerando matriz de confusão detalhada: {nome_modelo}")
        
        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Calcular matriz
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # ===== 1. Matriz de Confusão (Absoluta) =====
        ax1 = fig.add_subplot(gs[0, 0])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classes, yticklabels=classes,
                   ax=ax1, cbar_kws={'label': 'Contagem'})
        ax1.set_ylabel('Verdadeiro')
        ax1.set_xlabel('Predito')
        ax1.set_title('1. Matriz de Confusão (Absoluta)', fontweight='bold')
        
        # ===== 2. Matriz de Confusão (Normalizada) =====
        ax2 = fig.add_subplot(gs[0, 1])
        sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='YlOrRd',
                   xticklabels=classes, yticklabels=classes,
                   ax=ax2, cbar_kws={'label': 'Proporção'})
        ax2.set_ylabel('Verdadeiro')
        ax2.set_xlabel('Predito')
        ax2.set_title('2. Matriz de Confusão (Normalizada)', fontweight='bold')
        
        # ===== 3. Métricas por Classe =====
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.axis('off')
        
        report = classification_report(y_true, y_pred, target_names=classes, 
                                      output_dict=True)
        
        report_text = "MÉTRICAS POR CLASSE\n" + "="*40 + "\n\n"
        for classe in classes:
            if classe in report:
                report_text += f"{classe}:\n"
                report_text += f"  Precision: {report[classe]['precision']:.3f}\n"
                report_text += f"  Recall:    {report[classe]['recall']:.3f}\n"
                report_text += f"  F1-Score:  {report[classe]['f1-score']:.3f}\n"
                report_text += f"  Support:   {int(report[classe]['support'])}\n\n"
        
        report_text += "="*40 + "\n"
        report_text += f"Acurácia: {report['accuracy']:.3f}\n"
        report_text += f"Macro Avg F1: {report['macro avg']['f1-score']:.3f}\n"
        
        ax3.text(0.1, 0.95, report_text, transform=ax3.transAxes,
                fontsize=10, verticalalignment='top',
                family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        # ===== 4. Distribuição de Erros =====
        ax4 = fig.add_subplot(gs[1, 0])
        
        error_types = {
            'True Positive': cm[1, 1],
            'True Negative': cm[0, 0],
            'False Positive': cm[0, 1],
            'False Negative': cm[1, 0]
        }
        
        colors_err = ['#4CAF50', '#4CAF50', '#F44336', '#F44336']
        bars = ax4.bar(error_types.keys(), error_types.values(), color=colors_err, alpha=0.7)
        ax4.set_ylabel('Contagem')
        ax4.set_title('4. Distribuição de Predições', fontweight='bold')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3, axis='y')
        
        for bar, (label, value) in zip(bars, error_types.items()):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(value)}\n({value/cm.sum()*100:.1f}%)',
                    ha='center', va='bottom', fontsize=9)
        
        # ===== 5. Distribuição de Probabilidades =====
        if y_proba is not None:
            ax5 = fig.add_subplot(gs[1, 1:])
            
            # Separar por classe verdadeira
            proba_neg = y_proba[y_true == 0]
            proba_pos = y_proba[y_true == 1]
            
            ax5.hist(proba_neg, bins=50, alpha=0.6, label=classes[0], 
                    color='blue', density=True)
            ax5.hist(proba_pos, bins=50, alpha=0.6, label=classes[1], 
                    color='red', density=True)
            
            ax5.axvline(x=0.5, color='green', linestyle='--', linewidth=2,
                       label='Threshold = 0.5')
            
            ax5.set_xlabel('Probabilidade Predita')
            ax5.set_ylabel('Densidade')
            ax5.set_title('5. Distribuição de Probabilidades por Classe Real', 
                         fontweight='bold')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
        
        plt.suptitle(f'Análise de Matriz de Confusão - {nome_modelo}',
                    fontsize=14, fontweight='bold')
        
        # Salvar
        output_path = self.dir_output / f'matriz_confusao_{nome_modelo}.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
    
    # ========================================================================
    # 6. LEARNING CURVES
    # ========================================================================
    
    def plot_learning_curves(self, modelo, X, y, nome_modelo='Modelo', 
                            cv=5, n_jobs=-1):
        """
        Plota learning curves para diagnosticar overfitting/underfitting
        """
        print(f"\n📊 Gerando learning curves: {nome_modelo}")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Calcular learning curves
        print("   Calculando curvas (pode demorar)...")
        train_sizes, train_scores, test_scores = learning_curve(
            modelo, X, y, cv=cv, n_jobs=n_jobs,
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='roc_auc', random_state=42
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)
        
        # ===== Learning Curve =====
        ax1.plot(train_sizes, train_mean, 'o-', color='blue', 
                label='Score Treino')
        ax1.fill_between(train_sizes, train_mean - train_std,
                        train_mean + train_std, alpha=0.2, color='blue')
        
        ax1.plot(train_sizes, test_mean, 'o-', color='red',
                label='Score Validação')
        ax1.fill_between(train_sizes, test_mean - test_std,
                        test_mean + test_std, alpha=0.2, color='red')
        
        ax1.set_xlabel('Tamanho do Conjunto de Treino')
        ax1.set_ylabel('AUC-ROC Score')
        ax1.set_title('Learning Curve', fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        # ===== Gap de Generalização =====
        gap = train_mean - test_mean
        
        ax2.plot(train_sizes, gap, 'o-', color='purple', linewidth=2)
        ax2.fill_between(train_sizes, gap, alpha=0.3, color='purple')
        ax2.axhline(y=0, color='green', linestyle='--', linewidth=2,
                   label='Gap Ideal = 0')
        
        ax2.set_xlabel('Tamanho do Conjunto de Treino')
        ax2.set_ylabel('Gap (Treino - Validação)')
        ax2.set_title('Gap de Generalização', fontweight='bold')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        # Diagnóstico
        gap_final = gap[-1]
        if gap_final > 0.1:
            diagnosis = "⚠️ OVERFITTING detectado"
            color = 'red'
        elif test_mean[-1] < 0.7:
            diagnosis = "⚠️ UNDERFITTING detectado"
            color = 'orange'
        else:
            diagnosis = "✅ Boa generalização"
            color = 'green'
        
        fig.text(0.5, 0.02, diagnosis, ha='center', fontsize=12, 
                fontweight='bold', color=color,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.suptitle(f'Análise de Aprendizado - {nome_modelo}',
                    fontsize=14, fontweight='bold')
        
        # Salvar
        output_path = self.dir_output / f'learning_curves_{nome_modelo}.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
    
    # ========================================================================
    # 7. ANÁLISE DE FEATURES POR CLASSE
    # ========================================================================
    
    def plot_features_por_classe(self, X, y, feature_names, top_n=15,
                                 classes=['Não-Ilha', 'Ilha']):
        """
        Analisa como as features se comportam em cada classe
        """
        print(f"\n📊 Gerando análise de features por classe")
        
        df = pd.DataFrame(X, columns=feature_names)
        df['classe'] = y
        df['classe_nome'] = df['classe'].map({0: classes[0], 1: classes[1]})
        
        # Calcular diferença de médias
        means_0 = df[df['classe'] == 0][feature_names].mean()
        means_1 = df[df['classe'] == 1][feature_names].mean()
        diff = np.abs(means_1 - means_0)
        top_features = diff.nlargest(top_n).index
        
        # Limitar a 6 boxplots para caber no grid 3x3
        n_boxplots = min(6, len(top_features))
        
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.3)
        
        # ===== 1. Diferença de Médias =====
        ax1 = fig.add_subplot(gs[0, :])
        
        diff_sorted = diff[top_features].sort_values()
        colors_diff = plt.cm.RdYlGn(diff_sorted / diff_sorted.max())
        
        ax1.barh(range(len(diff_sorted)), diff_sorted.values, color=colors_diff)
        ax1.set_yticks(range(len(diff_sorted)))
        ax1.set_yticklabels(diff_sorted.index)
        ax1.set_xlabel('|Média Classe 1 - Média Classe 0|')
        ax1.set_title('1. Features com Maior Diferença entre Classes', 
                     fontweight='bold', fontsize=12)
        ax1.grid(True, alpha=0.3, axis='x')
        
        # ===== 2-7. Boxplots das top features =====
        for i, feature in enumerate(top_features[:n_boxplots]):
            ax = fig.add_subplot(gs[(i // 3) + 1, i % 3])
            
            df.boxplot(column=feature, by='classe_nome', ax=ax)
            ax.set_xlabel('')
            ax.set_ylabel(feature)
            ax.set_title(f'{feature}', fontweight='bold')
            plt.sca(ax)
            plt.xticks(rotation=45, ha='right')
            
        plt.suptitle('Análise de Features por Classe', 
                    fontsize=14, fontweight='bold', y=0.995)
        
        # Salvar
        output_path = self.dir_output / 'features_por_classe.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Salvo: {output_path}")
        
        return diff.sort_values(ascending=False)


# ============================================================================
# FUNÇÕES AUXILIARES
# ============================================================================

def gerar_relatorio_completo(visualizador, modelos_dict, X_train, y_train, 
                            X_test, y_test, feature_names, df_metricas=None):
    """
    Gera relatório completo com todas as visualizações
    
    Args:
        visualizador: Instância de VisualizadorModelos
        modelos_dict: Dict {nome: modelo_treinado}
        X_train, y_train: Dados de treino
        X_test, y_test: Dados de teste
        feature_names: Lista de nomes das features
        df_metricas: DataFrame com métricas (opcional)
    """
    print("\n" + "="*80)
    print("📊 GERANDO RELATÓRIO COMPLETO DE VISUALIZAÇÕES")
    print("="*80)
    
    # 1. Comparação entre modelos
    if df_metricas is not None:
        visualizador.plot_comparacao_modelos(df_metricas)
    
    # 2. Curvas ROC e PR
    visualizador.plot_curvas_roc_pr(modelos_dict, X_test, y_test)
    
    # 3. Análise de features por classe
    visualizador.plot_features_por_classe(X_test, y_test, feature_names)
    
    # 4. Para cada modelo: análises detalhadas
    for nome, modelo in modelos_dict.items():
        print(f"\n--- Analisando modelo: {nome} ---")
        
        # Feature importance
        df_importance = visualizador.plot_feature_importance_completo(
            modelo, X_test, y_test, feature_names, nome
        )
        
        # SHAP detalhado
        if SHAP_AVAILABLE:
            visualizador.plot_shap_detalhado(feature_names, nome)
        
        # Matriz de confusão
        y_pred = modelo.predict(X_test)
        y_proba = modelo.predict_proba(X_test)[:, 1] if hasattr(modelo, 'predict_proba') else None
        
        visualizador.plot_matriz_confusao_detalhada(
            y_test, y_pred, y_proba, nome
        )
        
        # Learning curves (apenas para top 3 modelos)
        # Verificar se deve gerar learning curves
        gerar_learning_curve = True
        if df_metricas is not None:
            # Verificar se coluna rank existe (pode ser 'rank' ou 'Rank')
            rank_col = None
            for col in ['rank', 'Rank']:
                if col in df_metricas.columns:
                    rank_col = col
                    break
            
            if rank_col and 'modelo' in df_metricas.columns:
                top_modelos = df_metricas.nsmallest(3, rank_col)['modelo'].values
                gerar_learning_curve = nome in top_modelos
        
        if gerar_learning_curve:
            # Usar amostra para learning curves (muito lento com dataset completo)
            n_sample = min(5000, len(X_train))
            idx_sample = np.random.choice(len(X_train), n_sample, replace=False)
            
            # Indexar corretamente (funciona para DataFrame e array)
            if hasattr(X_train, 'iloc'):
                X_sample = X_train.iloc[idx_sample]
                y_sample = y_train.iloc[idx_sample] if hasattr(y_train, 'iloc') else y_train[idx_sample]
            else:
                X_sample = X_train[idx_sample]
                y_sample = y_train[idx_sample]
            
            visualizador.plot_learning_curves(modelo, X_sample, y_sample, nome)
    
    print("\n" + "="*80)
    print("✅ RELATÓRIO COMPLETO GERADO!")
    print(f"📂 Arquivos salvos em: {visualizador.dir_output}")
    print("="*80)


if __name__ == "__main__":
    print("Módulo de visualizações carregado com sucesso!")
    print(f"SHAP disponível: {SHAP_AVAILABLE}")
