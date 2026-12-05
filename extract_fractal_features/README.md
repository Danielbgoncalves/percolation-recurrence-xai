# Extract Fractal Features (`extract_fractal_features/`)

## O que este módulo resolve
Este diretório concentra os algoritmos para extração de atributos e descritores fractais a partir das imagens brutas dos datasets (ex.: Displasia Epitelial e Câncer de Pulmão). O pipeline computa características baseadas em:
- **Percolação de Clusters** (`clustperc.py`, `clustpercEucl.py`, `clustpercManh.py`): Mede a conectividade e permeabilidade dos padrões espaciais.
- **Lacunaridade** (`lacunaridade.py`): Quantifica a distribuição de vazios e heterogeneidade da textura.
- **Dimensão Fractal (DF) / Matrizes de Probabilidade** (`pmr.py`, `pmrEucl.py`, `pmrManh.py`, `N.py`, `D.py`): Estima a complexidade geométrica multiescalar.

Todas as extrações consideram três métricas de distância geométrica: **Euclidiana**, **Manhattan** e **Minkowski (Chessboard)**.

---

## Relação com os demais módulos
- **Entrada:** Recebe as imagens brutas dos datasets em diretórios estruturados por classe.
- **Saída:** Gera e exporta tabelas com as características fractais extraídas para o diretório `descritores_csv/` (`displasia_completo/` e `pulmao_completo/`).
- **Continuidade do Pipeline:** Os descritores de percolação extraídos aqui e salvos em CSV serão transformados em imagens 2D pelo módulo `representations/`.

---

## Principais Arquivos
- `ScriptPercLACDF3Distances.py` / `SaveCSVPercCLACDF3Distances.py`: Scripts principais de extração de percolação, lacunaridade e dimensão fractal com as 3 distâncias e gravação em CSV.
- `clustperc*.py`: Implementações otimizadas (via Numba/JIT) para cálculo dos descritores de percolação.
- `pmr*.py` & `lacunaridade.py`: Matrizes de probabilidade e estimadores de lacunaridade e dimensão fractal.

---

## Créditos e Referências
O código deste módulo foi adaptado a partir do trabalho do autor **CARVALHO, RAFAEL**:
- Repositório: [Ensemble_Fractal_CNN/codigos-fractal at main · LIPAI-Org/Ensemble_Fractal_CNN](https://github.com/LIPAI-Org/Ensemble_Fractal_CNN/tree/main/codigos-fractal)
