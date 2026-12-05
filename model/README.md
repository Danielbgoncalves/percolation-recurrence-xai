# Modelos e Treinamento (`model/`)

## O que este módulo resolve
Este diretório implementa a arquitetura de aprendizado profundo (Deep Learning) para classificação de imagens biomédicas. O módulo contempla:
- **Modelos Convolucionais:** Implementações baseadas em `MobileNetV2` e `EfficientNet-B0`.
- **Abordagem Multimodal / Ensemble:** Suporte a branches individuais (alimentados exclusivamente com imagens originais ou exclusivamente com Recurrence Plots de percolação) e fusão das predições em ensemble.
- **Validação Robusta:** Execução com validação cruzada ($k$-fold cross-validation) e múltiplas sementes aleatórias (*seeds*) para garantir reprodutibilidade e significância estatística.
- **Avaliação de Desempenho:** Cálculo sistemático de métricas como acurácia, sensibilidade/recall, especificidade, precisão e F1-score ponderado/macro.

---

## Relação com os demais módulos
- **Entrada:** Utiliza os pares de imagens (imagens originais do dataset + imagens de Recurrence Plot geradas em `representations/`).
- **Saída:** Exporta as previsões de teste, matrizes de confusão e métricas médias para os diretórios de saída: `resultados_displasia/` e `resultados_pulmao/`.
- **Integração com XAI:** Os pesos salvos dos modelos treinados (`.pth`) e as saídas das predições servem de base direta para as análises de explicabilidade realizadas pelo módulo `xai/`.

---

## Principais Arquivos
- `dataset.py`: Classes de *Dataset* do PyTorch (`EnsembleDataset`, `EnsembleTestDataset`) para parear e transformar imagens originais e plots de recorrência.
- `model.py`: Definições das redes neurais, customizações de camadas finais e rotinas de carregamento de checkpoints.
- `train.py`: Laço de treinamento com validação cruzada, early stopping e salvamento dos melhores modelos.
- `metrics.py`: Computação das métricas de avaliação e exportação dos resultados em formato CSV.
- `run.py`: Script principal para disparo dos experimentos e testes.

---

## Contribuições
O desenvolvimento deste módulo contou com a contribuição de:
- [Luana-lrb (Luana Rodrigues Borges)](https://github.com/Luana-lrb)
- [guscmiranda (Gustavo Costa Miranda)](https://github.com/guscmiranda)
- [vitfrncs (Vitória Fernandes Costa Silva)](https://github.com/vitfrncs)
