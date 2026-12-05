# Percolation-based Recurrence Plots for Explainable AI (XAI)

Pipeline completo para classificação e explicabilidade de imagens biomédicas (Displasia Epitelial e Câncer de Pulmão) utilizando descritores fractais de percolação combinados com *Recurrence Plots* (RP) e Redes Neurais Convolucionais (CNNs).

---
## Contribuições
O desenvolvimento do artigo e do código tiveram contribuições de:
- [guscmiranda (Gustavo Costa Miranda)](https://github.com/guscmiranda)
- [Luana-lrb (Luana Rodrigues Borges)](https://github.com/Luana-lrb)
- [vitfrncs (Vitória Fernandes Costa Silva)](https://github.com/vitfrncs)

---

## Visão Geral do Pipeline

O projeto propõe uma abordagem multimodal e interpretável para o diagnóstico assistido por computador em histopatologia:

```
[ Imagens Médicas ] ──▶ [ extract_fractal_features/ ] ──▶ [ descritores_csv/ ]
                                                                 │
                                                                 ▼
[ Classificação CNN ] ◀── [ model/ ] ◀── [ representations/ (Recurrence Plots) ]
          │
          ▼
[ Avaliação & Métricas ] ──▶ [ resultados_displasia/ & resultados_pulmao/ ]
          │
          ▼
[ Interpretabilidade XAI ] ──▶ [ xai/ ] ──▶ [ analise_xai/ ]
```

1. **Extração Fractal (`extract_fractal_features/`)**: Cálculo de percolação de clusters (distâncias Euclidiana, Manhattan e Minkowski), lacunaridade e dimensão fractal sobre imagens originais.
2. **Descritores Tabulares (`descritores_csv/`)**: Armazenamento estruturado dos vetores de características para Displasia Epitelial e Câncer de Pulmão.
3. **Representações Visuais 2D (`representations/`)**: Transformação dos vetores de percolação em matrizes de *Recurrence Plot* ($224 \times 224$), com controle estrito de normalização treino/teste contra *data leakage*.
4. **Modelagem Multimodal (`model/`)**: Treinamento de CNNs (`MobileNetV2`, `EfficientNet-B0`) com validação cruzada $k$-fold e fusão multimodal (imagem original + Recurrence Plot).
5. **Métricas dos Modelos (`resultados_displasia/` e `resultados_pulmao/`)**: Registro de predições individuais, matrizes de confusão, métricas de teste consolidadas e históricos de treino.
6. **Arcabouço de XAI (`xai/`)**: Explicações com Grad-CAM, projeção inversa das ativações 2D para identificação dos descritores fractais 1D, testes de sanidade de Adebayo (randomização de pesos), métricas quantitativas de explicabilidade e comparações entre arquiteturas/datasets.
7. **Resultados Compilados de XAI (`analise_xai/`)**: Consolidação gráfica e quantitativa dos experimentos de interpretabilidade e relevância de bandas fractais.

---

## Estrutura de Módulos

| Diretório | Descrição |
|---|---|
| [`extract_fractal_features/`](extract_fractal_features/) | Algoritmos de percolação, lacunaridade e dimensão fractal |
| [`descritores_csv/`](descritores_csv/) | Tabelas CSV estruturadas com os descritores extraídos |
| [`representations/`](representations/) | Geração de matrizes e imagens de *Recurrence Plot* |
| [`model/`](model/) | Redes convolucionais, datasets multimodais e rotinas de treino |
| [`resultados_displasia/`](resultados_displasia/) | Predições e métricas para o conjunto de Displasia Epitelial |
| [`resultados_pulmao/`](resultados_pulmao/) | Predições e métricas para o conjunto de Câncer de Pulmão |
| [`xai/`](xai/) | Pipeline de explicabilidade (Grad-CAM, Adebayo, mapeamento inverso) |
| [`analise_xai/`](analise_xai/) | Compilado comparativo de mapas, gráficos e métricas de XAI |

---

## Requisitos e Configuração

Consulte os `README.md` específicos em cada diretório para detalhes de execução, dependências e parâmetros de cada módulo.
