# ESTAP - Sistema de Detecção de Ilhas de Calor Urbanas

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Sistema completo de detecção e análise de ilhas de calor urbanas utilizando machine learning e dados de sensoriamento remoto.

## 🌡️ Sobre o Projeto

Este projeto implementa um pipeline completo para:
- **Modelagem preditiva** de ilhas de calor utilizando múltiplos algoritmos de ML
- **Análise espacial** com visualizações georreferenciadas
- **Interpretabilidade** dos modelos com SHAP e feature importance
- **Validação espacial** das predições

### Características Principais

✨ **Machine Learning**
- Ensemble de 3 modelos: Random Forest, Gradient Boosting, Extra Trees
- Balanceamento automático de classes (SMOTE)
- Validação cruzada estratificada
- Seleção inteligente de features

📊 **Visualizações**
- Mapas de probabilidade com LULC (Land Use/Land Cover) como basemap
- Análise de incerteza entre modelos
- Mapas de risco por tipo de uso do solo
- Comparação visual entre modelos

🔬 **Análise Espacial**
- Estatísticas por classe de uso do solo
- Análise de correlação espacial (Moran's I)
- Validação cruzada espacial
- Métricas de performance detalhadas

## 🚀 Instalação

### Requisitos

- Python 3.8+
- GDAL (para processamento geoespacial)

### Setup

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/ESTAP.git
cd ESTAP

# 2. Crie ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# 3. Instale dependências
pip install -r requirements.txt

# 4. Instale pacotes de visualização (opcional)
bash instalar_visualizacoes.sh
```

## 📁 Estrutura do Projeto

```
ESTAP/
├── pipe_modelagem.py          # Pipeline principal de modelagem
├── pipe.py                    # Pipeline de preparação de dados
├── visualizacoes_modelos.py   # Visualizações de ML (SHAP, feature importance)
├── visualizacoes_mapas.py     # Visualizações espaciais (mapas)
├── spatial_analysis_lulc.py   # Análise espacial por LULC
├── spatial_prediction_validation.py  # Validação espacial
│
├── gerar_visualizacoes.py     # Script para regenerar visualizações
├── gerar_mapas.py             # Script para regenerar mapas
├── complete_integration_script.py  # Pipeline completo
│
├── dataset/                   # Dados de entrada (não versionado)
├── modelos/                   # Modelos treinados (*.joblib)
├── metricas/                  # Métricas de validação (JSON/CSV)
├── predicoes_espaciais/       # Rasters de probabilidade (não versionado)
├── visualizacoes/             # Imagens geradas (não versionado)
│   └── mapas/
├── analise_espacial/          # Resultados de análise espacial
│   ├── mapas/
│   ├── estatisticas/
│   └── tabelas/
│
├── requirements.txt           # Dependências Python
├── .gitignore                # Arquivos ignorados
└── README.md                 # Este arquivo
```

## 🎯 Como Usar

### 1. Preparar Dados

```bash
# Coloque seu arquivo GeoTIFF em dataset/
# Estrutura esperada: arquivo com múltiplas bandas (covariáveis)
```

### 2. Treinar Modelos

```bash
python pipe_modelagem.py
```

Isso irá:
- Carregar e preparar dados
- Treinar 3 modelos (Random Forest, Gradient Boosting, Extra Trees)
- Gerar métricas de validação
- Fazer predições espaciais
- Salvar modelos em `modelos/`

### 3. Gerar Visualizações

```bash
# Visualizações de ML (SHAP, feature importance, ROC, etc.)
python gerar_visualizacoes.py

# Mapas espaciais
python gerar_mapas.py
```

### 4. Análise Espacial

```bash
# Análise detalhada por tipo de uso do solo
python spatial_analysis_lulc.py

# Validação espacial
python spatial_prediction_validation.py
```

## 📊 Outputs Gerados

### Modelos
- `modelos/modelo_Random_Forest_*.joblib`
- `modelos/modelo_Gradient_Boosting_*.joblib`
- `modelos/modelo_Extra_Trees_*.joblib`
- `modelos/indice_modelos_*.json` (metadados)

### Métricas
- `metricas/metricas_validacao_*.csv` (AUC, F1, Precision, Recall)
- `metricas/metricas_detalhadas_*.json` (detalhes completos)

### Visualizações ML
- `comparacao_modelos.png` - Comparação de performance
- `curvas_roc_pr_*.png` - Curvas ROC e Precision-Recall
- `feature_importance_*.png` - Importância de features
- `shap_detalhado_*.png` - Análise SHAP
- `matriz_confusao_*.png` - Matriz de confusão
- `learning_curves_*.png` - Curvas de aprendizado

### Mapas Espaciais
- `mapa_probabilidade_*.png` - Probabilidade por modelo
- `comparacao_modelos_mapas.png` - Comparação visual
- `mapa_incerteza.png` - Análise de incerteza
- `mapa_risco_lulc_*.png` - Risco por uso do solo

### Análise Espacial
- Estatísticas por classe LULC (CSV)
- Mapas de correlação espacial
- Tabelas de validação cruzada espacial

## 🔧 Configuração

### Features Utilizadas

O sistema utiliza 18 features derivadas de sensoriamento remoto:

**Bandas Espectrais:**
- Blue, Green, Red, NIR, SWIR1, SWIR2, SWIR3

**Índices de Vegetação:**
- NDVI (Normalized Difference Vegetation Index)
- EVI (Enhanced Vegetation Index)
- SAVI (Soil-Adjusted Vegetation Index)

**Índices de Água:**
- NDWI (Normalized Difference Water Index)
- MNDWI (Modified NDWI)

**Índices Urbanos:**
- NDBI (Normalized Difference Built-up Index)
- UI (Urban Index)
- BSI (Bare Soil Index)

**Outros:**
- NDMI (Normalized Difference Moisture Index)
- ALBEDO (reflectância)
- Landcover (tipo de uso do solo)

### Parâmetros dos Modelos

```python
# Random Forest
n_estimators=300
max_depth=20
min_samples_split=5
class_weight='balanced'

# Gradient Boosting
n_estimators=200
learning_rate=0.1
max_depth=10
subsample=0.8

# Extra Trees
n_estimators=300
max_depth=25
min_samples_split=5
class_weight='balanced'
```

## 📈 Performance

Resultados típicos em dados de teste:

| Modelo | AUC-ROC | F1-Score | Precision | Recall |
|--------|---------|----------|-----------|--------|
| Gradient Boosting | 0.95+ | 0.85+ | 0.88+ | 0.82+ |
| Extra Trees | 0.94+ | 0.84+ | 0.86+ | 0.82+ |
| Random Forest | 0.93+ | 0.83+ | 0.85+ | 0.81+ |

## 🛠️ Tecnologias

- **Processamento de Dados:** NumPy, Pandas, Rasterio
- **Machine Learning:** Scikit-learn, Imbalanced-learn
- **Visualização:** Matplotlib, Seaborn
- **Interpretabilidade:** SHAP
- **Análise Espacial:** Rasterio, PySAL, GeoPandas
- **Estatística:** SciPy

## 📝 Documentação Adicional

- [`EXEMPLOS_JUSTIFICATIVAS.md`](EXEMPLOS_JUSTIFICATIVAS.md) - Exemplos de uso e justificativas técnicas
- [`MELHORIAS_MAPAS.md`](MELHORIAS_MAPAS.md) - Histórico de melhorias nos mapas

## 🤝 Contribuindo

Contribuições são bem-vindas! Por favor:

1. Fork o projeto
2. Crie uma branch para sua feature (`git checkout -b feature/MinhaFeature`)
3. Commit suas mudanças (`git commit -m 'Adiciona MinhaFeature'`)
4. Push para a branch (`git push origin feature/MinhaFeature`)
5. Abra um Pull Request

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

## ✉️ Contato

Para questões ou sugestões, abra uma issue no GitHub.

---

**Desenvolvido com ❤️ para detecção de ilhas de calor urbanas**
