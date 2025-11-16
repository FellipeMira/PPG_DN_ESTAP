#!/bin/bash
# Script de Instalação de Dependências para Visualizações

echo "================================================================================"
echo "📦 INSTALAÇÃO DE DEPENDÊNCIAS - SISTEMA DE VISUALIZAÇÕES"
echo "================================================================================"
echo ""

# Verificar se está em ambiente virtual
if [[ "$VIRTUAL_ENV" != "" ]]; then
    echo "✅ Ambiente virtual detectado: $VIRTUAL_ENV"
else
    echo "⚠️  Não está em ambiente virtual"
    echo "   Recomendado: source venv/bin/activate"
    echo ""
    read -p "Continuar mesmo assim? (s/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Ss]$ ]]; then
        exit 1
    fi
fi

echo ""
echo "🔍 Verificando dependências existentes..."
echo ""

# Função para verificar pacote
check_package() {
    python3 -c "import $1" 2>/dev/null
    if [ $? -eq 0 ]; then
        VERSION=$(python3 -c "import $1; print($1.__version__)" 2>/dev/null)
        echo "  ✅ $1 ($VERSION) - já instalado"
        return 0
    else
        echo "  ❌ $1 - NÃO instalado"
        return 1
    fi
}

# Verificar pacotes essenciais
echo "📦 Pacotes Essenciais:"
check_package numpy
check_package pandas
check_package matplotlib
check_package seaborn
check_package sklearn
check_package joblib
check_package rasterio

echo ""
echo "🎯 Pacote de Interpretabilidade:"
if check_package shap; then
    SHAP_INSTALLED=true
else
    SHAP_INSTALLED=false
fi

echo ""
echo "================================================================================"

if [ "$SHAP_INSTALLED" = true ]; then
    echo "✅ Todas as dependências já instaladas!"
    echo ""
    echo "Você está pronto para gerar visualizações:"
    echo "  python3 gerar_visualizacoes.py"
    echo ""
else
    echo "📥 SHAP não está instalado"
    echo ""
    echo "SHAP (SHapley Additive exPlanations) é ALTAMENTE RECOMENDADO para:"
    echo "  • Explicar predições de modelos"
    echo "  • Identificar impacto de cada feature"
    echo "  • Gerar visualizações de interpretabilidade"
    echo "  • Justificar decisões do modelo"
    echo ""
    read -p "Deseja instalar SHAP agora? (s/n) " -n 1 -r
    echo
    
    if [[ $REPLY =~ ^[Ss]$ ]]; then
        echo ""
        echo "📦 Instalando SHAP..."
        pip install shap
        
        if [ $? -eq 0 ]; then
            echo ""
            echo "✅ SHAP instalado com sucesso!"
        else
            echo ""
            echo "⚠️  Erro ao instalar SHAP via pip"
            echo "   Tentando via conda..."
            conda install -c conda-forge shap -y
            
            if [ $? -eq 0 ]; then
                echo "✅ SHAP instalado com sucesso via conda!"
            else
                echo "❌ Não foi possível instalar SHAP"
                echo "   Você pode continuar sem SHAP, mas perderá visualizações importantes"
            fi
        fi
    else
        echo ""
        echo "⚠️  SHAP não será instalado"
        echo "   Algumas visualizações não estarão disponíveis"
        echo ""
        echo "Para instalar depois:"
        echo "  pip install shap"
    fi
fi

echo ""
echo "================================================================================"
echo "🎨 PRONTO PARA GERAR VISUALIZAÇÕES!"
echo "================================================================================"
echo ""
echo "Opção 1: Pipeline completo (dados + treino + visualizações)"
echo "  python3 pipe_modelagem.py"
echo ""
echo "Opção 2: Apenas visualizações (modelos já treinados)"
echo "  python3 gerar_visualizacoes.py"
echo ""
echo "Opção 3: Ver guia completo"
echo "  cat GUIA_VISUALIZACOES.md"
echo ""
echo "================================================================================"
