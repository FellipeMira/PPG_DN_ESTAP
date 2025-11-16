# Dataset Directory

Esta pasta deve conter os arquivos GeoTIFF de entrada com as covariáveis para o modelo.

## Estrutura Esperada

```
dataset/
└── ilhas_calor_dataset_completo.tif  # Arquivo principal com 21 bandas
```

## Formato do Arquivo

O arquivo GeoTIFF deve conter as seguintes bandas (na ordem):

1. **blue** - Banda azul
2. **green** - Banda verde
3. **red** - Banda vermelha
4. **nir** - Near Infrared
5. **swir1** - Short-Wave Infrared 1
6. **swir2** - Short-Wave Infrared 2
7. **swir3** - Short-Wave Infrared 3
8. **thermal** - Banda térmica
9. **NDVI** - Normalized Difference Vegetation Index
10. **EVI** - Enhanced Vegetation Index
11. **NDWI** - Normalized Difference Water Index
12. **NDBI** - Normalized Difference Built-up Index
13. **NDMI** - Normalized Difference Moisture Index
14. **SAVI** - Soil-Adjusted Vegetation Index
15. **BSI** - Bare Soil Index
16. **UI** - Urban Index
17. **MNDWI** - Modified NDWI
18. **ALBEDO** - Albedo/reflectância
19. **landcover** - Tipo de uso do solo (LULC)
20. **longitude** - Coordenada X
21. **latitude** - Coordenada Y

## Notas

- O arquivo não é versionado no Git devido ao tamanho
- Certifique-se de que o sistema de coordenadas está correto
- Valores NaN devem ser tratados adequadamente
