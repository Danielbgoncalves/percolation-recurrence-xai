# Descritores em CSV (`descritores_csv/`)

## O que este módulo resolve
Armazena os arquivos tabulares estruturados (formato CSV) gerados a partir do cálculo de atributos fractais sobre as coleções de imagens dos experimentos. Os conjuntos de dados abrangidos são:
- **Displasia Epitelial** (`displasia_completo/`)
- **Câncer de Pulmão** (`pulmao_completo/`)

Cada arquivo CSV reúne as métricas extraídas por amostra:
- Descritores de **Percolação** (`perc`)
- Descritores de **Lacunaridade** (`lac`)
- Descritores de **Dimensão Fractal** (`df`)
- Metadados de identificação (`image_name`, `subfolder`, caminhos completos).

---
 
## Relação com os demais módulos
- **Origem:** Arquivos gerados a partir da execução dos scripts de `extract_fractal_features/`.
- **Consumo em `representations/`:** O módulo de representações lê esses CSVs, extrai as séries numéricas de percolação (`perc`) e as mapeia no espaço bidimensional gerando os *Recurrence Plots* (RP).
- **Consumo indireto em `model/`:** As imagens geradas a partir destes dados alimentam os ramos de redes neurais convolucionais (CNNs).

---

## Estrutura do Diretório
- `displasia_completo/`:
  - `result_perc_lacdf.csv`: Tabela consolidada com todas as features e classes do dataset de displasia.
  - `result_perc_lacdf_with_paths.csv`: Tabela com caminhos absolutos das imagens originais.
- `pulmao_completo/`:
  - `result_perc_lacdf.csv`: Tabela consolidada de atributos para o dataset de câncer de pulmão.
  - `result_perc_lacdf_with_paths.csv`: Tabela com caminhos absolutos das imagens originais.
