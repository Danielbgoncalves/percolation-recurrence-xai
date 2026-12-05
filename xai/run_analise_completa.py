"""
run_analise_completa.py

Orquestrador único da Etapa "análise XAI completa".
"""

import os
import time
import traceback
import numpy as np
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import pandas as pd

from model.utils import (
    SEEDS,
    transform_originais,
    transform_recplot,
)
from model.dataset import EnsembleTestDataset

from xai.loader import (
    carregar_todos_os_branches,
    obter_camada_alvo,
    BRANCH_FILES,
)

from xai.attributions import (
    gerar_atribuicao,
    desnormalizar,
)

from xai.case_selection import (
    BRANCH_PARA_CENARIO_INDIVIDUAL,
    casos_por_confianca,
    casos_por_margem,
)

from xai.seed_aggregation import (
    mapa_agregado_para_amostra,
    figura_mapa_agregado,
    salvar_mapas_agregados,
    seed_mais_representativa,
)

from xai.threshold_analysis import _heatmap_unico
from xai.threshold_analysis_v2 import executar_limiar_v2

from xai.xai_metrics import xai_metrics_to_csv

from xai.comparacao_arquiteturas import (
    comparar_arquiteturas_em_lotes,
    cruzar_com_predicoes,
    resumo_concordancia_vs_ensemble,
    resumir_comparacao,
)

from xai.comparacao_datasets import (
    importancia_por_banda_dataset,
    resumo_importancia_por_banda,
    comparar_importancia_entre_datasets,
    figura_comparacao_bandas,
)

from xai.comparacao_grupos_descritores import (
    comparar_preenchimentos,
    importancia_por_grupo_dataset_v2,
    resumir_importancia_v2,
    comparar_importancia_por_grupo_entre_datasets,
    figura_comparacao_grupos,
)

from xai.sanity_check import (
    executar_sanity_check_dataset
)


# ============================================================
# CONFIGURAÇÃO
# ============================================================

RAIZ_SAIDA = "analise_xai2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------
# MÉTODOS
# ------------------------------------------------------------

METODOS = [
    "gradcam",
    "ig",
    "occlusion",
]

METODOS_SANITY_CHECK = [
    "gradcam",
    "ig",
    "occlusion",
]

# Seed aggregation continua apenas com GradCAM porque é muito caro.
METODOS_SEED_AGGREGATION = [
    "gradcam",
]


# ------------------------------------------------------------
# PARÂMETROS GERAIS
# ------------------------------------------------------------

MARGEM_MAX = 0.1

# Para GradCAM e IG:
# None = todas as amostras disponíveis.
N_AMOSTRAS_XAI_METRICS = None

# Sanity check: número de imagens sorteadas por classe verdadeira.
# A mesma seleção será usada em todas as seeds, branches e métodos.
N_AMOSTRAS_SANITY_POR_CLASSE = 5
SEED_SELECAO_SANITY = 2026

# ------------------------------------------------------------
# PARÂMETRO ESPECÍFICO PARA OCCLUSION
# ------------------------------------------------------------
# None = todas as amostras disponíveis, mas é MUITO caro
N_AMOSTRAS_XAI_METRICS_OCCLUSION = None 


# ------------------------------------------------------------
# OUTRAS ANÁLISES
# ------------------------------------------------------------

N_AMOSTRAS_COMPARACAO_DATASETS = 50

N_AMOSTRAS_SEED_AGG_POR_CATEGORIA = 2


# ------------------------------------------------------------
# EXEMPLOS
# ------------------------------------------------------------

SEED_FIXA_EXEMPLOS = SEEDS[0]

SAMPLE_FIXA_EXEMPLO = 0


# ============================================================
# DATASETS
# ============================================================

DATASETS = [
    dict(
        nome="displasia",
        classes=["healthy", "severe"],
        num_classes=2,

        test_dir=(
            r"C:\Dataset\oral\teste"
        ),

        models_dir="resultados_displasia/models",

        predicoes_csv="resultados_displasia/predicoes.csv",

        resultados_testes_csv=(
            "resultados_displasia/resultados_testes.csv"
        ),
    ),

    dict(
        nome="pulmao",
        classes=["aca_md", "nor", "scc_md"],
        num_classes=3,

        test_dir=(
            r"C:\Dataset\lung\teste"
        ),

        models_dir="resultados_pulmao/models",

        predicoes_csv="resultados_pulmao/predicoes.csv",

        resultados_testes_csv=(
            "resultados_pulmao/resultados_testes.csv"
        ),
    ),
]


# ============================================================
# CENÁRIOS
# ============================================================

CENARIO_ENSEMBLE_POR_REPRESENTACAO = {
    "orig": "MobileNet_Original + EffNet_Original",
    "recplot": "MobileNet_RecPlot + EffNet_RecPlot",
}


# ============================================================
# INFRAESTRUTURA
# ============================================================

def caminho_log():
    return os.path.join(
        RAIZ_SAIDA,
        "logs",
        "execucao.log",
    )


def log(msg):
    linha = (
        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
        f"{msg}"
    )

    print(linha)

    with open(
        caminho_log(),
        "a",
        encoding="utf-8",
    ) as f:
        f.write(linha + "\n")


def criar_estrutura_pastas():
    """
    Cria todas as subpastas antes da execução.

    IMPORTANTE:
        exist_ok=True significa que as pastas existentes
        não são apagadas.
    """

    subpastas_por_dataset = [
        "heatmaps_exemplo",
        "xai_metricas",
        "limiar",
        "seed_aggregation",
        "comparacao_arquiteturas",
        "sanity_check",
    ]

    os.makedirs(
        os.path.join(RAIZ_SAIDA, "logs"),
        exist_ok=True,
    )

    os.makedirs(
        os.path.join(RAIZ_SAIDA, "_checkpoints"),
        exist_ok=True,
    )

    os.makedirs(
        os.path.join(RAIZ_SAIDA, "comparacao_datasets"),
        exist_ok=True,
    )

    os.makedirs(
        os.path.join(RAIZ_SAIDA, "comparacao_datasets_grupos"),
        exist_ok=True,
    )

    for cfg in DATASETS:

        nome = cfg["nome"]

        for sub in subpastas_por_dataset:

            for metodo in METODOS:

                os.makedirs(
                    os.path.join(
                        RAIZ_SAIDA,
                        nome,
                        sub,
                        metodo,
                    ),
                    exist_ok=True,
                )

    log(
        f"Estrutura de pastas verificada em "
        f"{RAIZ_SAIDA}/"
    )


# ============================================================
# CHECKPOINT
# ============================================================

def rodar_etapa(nome_etapa, func):
    """
    Executa uma etapa usando checkpoint.

    Se:
        analise_xai/_checkpoints/NOME.OK

    existir, a etapa não será executada novamente.

    Se ocorrer erro:
        - registra o erro;
        - NÃO cria o checkpoint;
        - continua para a próxima etapa.

    Assim, uma etapa que falhou poderá ser tentada novamente
    em uma execução posterior.
    """

    marcador = os.path.join(
        RAIZ_SAIDA,
        "_checkpoints",
        f"{nome_etapa}.OK",
    )

    if os.path.exists(marcador):

        log(
            f"[PULANDO] {nome_etapa} "
            f"(checkpoint já existe)"
        )

        return

    log(
        f"[INICIO] {nome_etapa}"
    )

    inicio = time.time()

    try:

        func()

        with open(
            marcador,
            "w",
            encoding="utf-8",
        ) as f:

            f.write(
                f"concluída em "
                f"{datetime.now().isoformat()}\n"
            )

        log(
            f"[OK] {nome_etapa} — "
            f"{time.time() - inicio:.1f}s"
        )

    except Exception as e:

        log(
            f"[ERRO] {nome_etapa}: "
            f"{repr(e)}"
        )

        log(
            traceback.format_exc()
        )


# ============================================================
# DATASET
# ============================================================

def carregar_dataset(cfg):

    return EnsembleTestDataset(
        cfg["test_dir"],
        cfg["classes"],
        transform_original=transform_originais,
        transform_recplot=transform_recplot,
    )


# ============================================================
# HEATMAPS DE EXEMPLO
# ============================================================

def etapa_heatmaps_exemplo(
    cfg,
    dataset,    
    metodo,
):

    import matplotlib.pyplot as plt

    branches = carregar_todos_os_branches(
        SEED_FIXA_EXEMPLOS,
        cfg["num_classes"],
        models_dir=cfg["models_dir"],
        device=DEVICE,
    )

    img_orig, img_rec, label = dataset[
        SAMPLE_FIXA_EXEMPLO
    ]

    target_class = (
        int(label.item())
        if isinstance(label, torch.Tensor)
        else int(label)
    )

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(16, 4),
    )

    for ax, (
        nome_branch,
        modelo,
    ) in zip(
        axes,
        branches.items(),
    ):

        if modelo is None:

            ax.axis("off")
            continue

        tipo_dataset = BRANCH_FILES[
            nome_branch
        ][1]

        input_tensor = (
            img_orig
            if tipo_dataset == "originais"
            else img_rec
        )

        mapa = _heatmap_unico(
            modelo,
            input_tensor,
            target_class,
            metodo=metodo,
        )

        fundo = desnormalizar(
            input_tensor,
            tipo=(
                "orig"
                if tipo_dataset == "originais"
                else "rec"
            ),
        )

        ax.imshow(fundo)
        if metodo == "ig":

            limiar = np.percentile(mapa, 95)

            
            alpha = np.where(
                mapa >= limiar,
                0.8,
                0.0
            )

            ax.imshow(
                mapa,
                cmap="jet",
                alpha=alpha,
                vmin=limiar,
                vmax=mapa.max(),
            )

        else:
            ax.imshow(
                mapa,
                cmap="jet",
                alpha=0.5,
            )

        ax.set_title(
            nome_branch,
            fontsize=10,
        )

        ax.axis("off")

    fig.suptitle(
        f"{cfg['nome']} — seed "
        f"{SEED_FIXA_EXEMPLOS} — amostra "
        f"{SAMPLE_FIXA_EXEMPLO} — {metodo}"
    )

    plt.tight_layout()

    caminho = os.path.join(
        RAIZ_SAIDA,
        cfg["nome"],
        "heatmaps_exemplo",
        metodo,
        "exemplo_4_branches.png",
    )

    fig.savefig(
        caminho,
        dpi=150,
    )

    plt.close(fig)


# ============================================================
# XAI METRICS
# ============================================================

def etapa_xai_metrics(
    cfg,
    dataset,
    metodo,
):
    """
    Executa xai_metrics.py.

    A diferença importante desta versão:

        GradCAM -> todas as amostras
        IG      -> todas as amostras
        Occlusion -> somente
                     N_AMOSTRAS_XAI_METRICS_OCCLUSION

    """

    out_dir = os.path.join(
        RAIZ_SAIDA,
        cfg["nome"],
        "xai_metricas",
        metodo,
    )

    # --------------------------------------------------------
    # Escolha da quantidade de amostras
    # --------------------------------------------------------

    if metodo == "occlusion":

        n_amostras = (
            N_AMOSTRAS_XAI_METRICS_OCCLUSION
        )

        log(
            f"[XAI METRICS] {cfg['nome']} / "
            f"{metodo}: usando somente "
            f"{n_amostras} amostras "
            f"(redução de custo)"
        )

    else:

        n_amostras = (
            N_AMOSTRAS_XAI_METRICS
        )

        log(
            f"[XAI METRICS] {cfg['nome']} / "
            f"{metodo}: usando todas as "
            f"amostras"
        )

    # --------------------------------------------------------
    # Chamada original
    # --------------------------------------------------------

    xai_metrics_to_csv(
        seeds=SEEDS,
        num_classes=cfg["num_classes"],
        models_dir=cfg["models_dir"],
        dataset=dataset,
        output_dir=out_dir,
        metodo=metodo,
        n_amostras=n_amostras,
        device=DEVICE,
    )


# ============================================================
# LIMIAR
# ============================================================

def etapa_limiar_v2(cfg, dataset):
    executar_limiar_v2(
        cfg["predicoes_csv"],
        dataset,
        cfg["nome"],
        os.path.join(RAIZ_SAIDA, cfg["nome"], "limiar", "gradcam"),
        cfg["models_dir"],
        seeds=SEEDS,
        device=DEVICE,
        pacientes_csv=cfg.get("pacientes_csv"),
    )


# ============================================================
# SEED AGGREGATION
# ============================================================

def etapa_seed_aggregation(
    cfg,
    dataset,
    metodo,
):

    df_pred = pd.read_csv(
        cfg["predicoes_csv"]
    )

    out_dir = os.path.join(
        RAIZ_SAIDA,
        cfg["nome"],
        "seed_aggregation",
        metodo,
    )

    for (
        nome_branch,
        cenario,
    ) in BRANCH_PARA_CENARIO_INDIVIDUAL.items():

        samples_acerto = casos_por_confianca(
            df_pred,
            SEED_FIXA_EXEMPLOS,
            cenario,
            tipo="acerto_confiante",
            n=N_AMOSTRAS_SEED_AGG_POR_CATEGORIA,
        )

        samples_erro = casos_por_confianca(
            df_pred,
            SEED_FIXA_EXEMPLOS,
            cenario,
            tipo="erro_confiante",
            n=N_AMOSTRAS_SEED_AGG_POR_CATEGORIA,
        )

        df_fronteira = casos_por_margem(
            df_pred,
            SEED_FIXA_EXEMPLOS,
            cenario,
            margem_max=MARGEM_MAX,
        )

        samples_fronteira = (
            df_fronteira[
                "sample"
            ]
            .head(
                N_AMOSTRAS_SEED_AGG_POR_CATEGORIA
            )
            .tolist()
        )

        amostras_marcadas = (
            [
                (s, "acerto_confiante")
                for s in samples_acerto
            ]
            +
            [
                (s, "erro_confiante")
                for s in samples_erro
            ]
            +
            [
                (s, "fronteira")
                for s in samples_fronteira
            ]
        )

        for (
            sample,
            categoria,
        ) in amostras_marcadas:

            linha = df_pred[
                (df_pred["seed"]
                 == SEED_FIXA_EXEMPLOS)
                &
                (df_pred["cenario"]
                 == cenario)
                &
                (df_pred["sample"]
                 == sample)
            ]

            if linha.empty:
                continue

            target_class = int(
                linha.iloc[0]["y_pred"]
            )

            img_orig, img_rec, label = (
                dataset[sample]
            )

            media, desvio, seeds_usadas = (
                mapa_agregado_para_amostra(
                    nome_branch,
                    img_orig,
                    img_rec,
                    target_class,
                    cfg["num_classes"],
                    seeds=SEEDS,
                    models_dir=cfg["models_dir"],
                    metodo=metodo,
                    device=DEVICE,
                )
            )

            nome_base = (
                f"{nome_branch}_"
                f"{categoria}_"
                f"amostra{sample}"
            )

            salvar_mapas_agregados(
                media,
                desvio,
                seeds_usadas,
                out_dir,
                nome_base,
            )

            tipo_dataset = BRANCH_FILES[
                nome_branch
            ][1]

            fundo = desnormalizar(
                img_orig
                if tipo_dataset == "originais"
                else img_rec,
                tipo=(
                    "orig"
                    if tipo_dataset == "originais"
                    else "rec"
                ),
            )

            fig = figura_mapa_agregado(
                media,
                desvio,
                img_fundo=fundo,
                titulo=(
                    f"{nome_branch} — "
                    f"{categoria} — "
                    f"amostra {sample}"
                ),
            )

            fig.savefig(
                os.path.join(
                    out_dir,
                    f"{nome_base}.png",
                ),
                dpi=150,
            )

            import matplotlib.pyplot as plt

            plt.close(fig)


# ============================================================
# COMPARAÇÃO DE ARQUITETURAS
# ============================================================

def etapa_comparacao_arquiteturas(cfg, dataset, metodo):
    df_pred = pd.read_csv(cfg["predicoes_csv"])
    indices = range(len(dataset))
    if not indices:
        raise ValueError(f"Conjunto de teste vazio para {cfg['nome']}.")

    amostras = pd.DataFrame({
        "sample": indices,
        "target_class": [int(item["label"]) for item in dataset.data],
    })
    predicoes_por_seed = {}
    for seed in SEEDS:
        for representacao, cenario in CENARIO_ENSEMBLE_POR_REPRESENTACAO.items():
            predicoes = cruzar_com_predicoes(
                amostras, df_pred, seed, cenario, exigir_todas_amostras=True,
            )
            if not predicoes["target_class"].eq(predicoes["y_true"]).all():
                raise ValueError(f"Rótulos de teste divergentes para seed {seed}, {cenario}.")
            predicoes_por_seed[seed, representacao] = predicoes.drop(columns="target_class")

    partes = {representacao: [] for representacao in CENARIO_ENSEMBLE_POR_REPRESENTACAO}
    for seed in SEEDS:
        branches = carregar_todos_os_branches(
            seed, cfg["num_classes"], models_dir=cfg["models_dir"], device=DEVICE,
        )
        ausentes = [branch for branch in BRANCH_FILES if branches.get(branch) is None]
        if ausentes:
            raise FileNotFoundError(f"Modelos indisponíveis na seed {seed}: {', '.join(ausentes)}")
        for representacao in partes:
            log(f"[COMPARAÇÃO] {cfg['nome']} | {metodo} | {representacao} | seed {seed}")
            comparacao = comparar_arquiteturas_em_lotes(
                branches, dataset, indices, representacao, metodo=metodo,
            )
            linhas = comparacao.merge(
                predicoes_por_seed[seed, representacao], on="sample", validate="one_to_one",
            )
            if len(linhas) != len(indices) or not linhas["target_class"].eq(linhas["y_true"]).all():
                raise ValueError(f"Pareamento das atribuições divergente para seed {seed}, {representacao}.")
            partes[representacao].append(linhas.assign(
                dataset=cfg["nome"],
                method=metodo,
                seed=seed,
                true_class_name=linhas["y_true"].map(dict(enumerate(cfg["classes"]))),
            ))
        del branches

    out_dir = Path(RAIZ_SAIDA) / cfg["nome"] / "comparacao_arquiteturas" / metodo
    out_dir.mkdir(parents=True, exist_ok=True)
    totais = {representacao: pd.concat(tabelas, ignore_index=True) for representacao, tabelas in partes.items()}
    todas = pd.concat(totais.values(), ignore_index=True)
    with TemporaryDirectory(dir=out_dir) as temporario:
        pasta = Path(temporario)
        for representacao, total in totais.items():
            total.to_csv(pasta / f"comparacao_{representacao}.csv", index=False)
            resumo_concordancia_vs_ensemble(total).to_csv(pasta / f"resumo_{representacao}.csv")
        resumir_comparacao(todas).to_csv(pasta / "resumo_geral.csv", index=False)
        resumir_comparacao(todas, ("y_true", "true_class_name")).to_csv(
            pasta / "resumo_por_classe.csv", index=False,
        )
        for arquivo in pasta.iterdir():
            arquivo.replace(out_dir / arquivo.name)


# ============================================================
# SANITY CHECK
# ============================================================
def etapa_sanity_check(cfg, dataset):

    df_predicoes = pd.read_csv(cfg["predicoes_csv"])

    out_dir = os.path.join(
        RAIZ_SAIDA,
        cfg["nome"],
        "sanity_check",
    )

    executar_sanity_check_dataset(
        dataset=dataset,
        df_predicoes=df_predicoes,
        dataset_nome=cfg["nome"],
        class_names=cfg["classes"],
        seeds=SEEDS,
        models_dir=cfg["models_dir"],
        output_dir=out_dir,
        metodos=METODOS_SANITY_CHECK,
        n_por_classe=N_AMOSTRAS_SANITY_POR_CLASSE,
        random_state=SEED_SELECAO_SANITY,
        device=DEVICE,
    )


# ============================================================
# COMPARAÇÃO ENTRE DATASETS
# ============================================================

def etapa_comparacao_datasets(
    datasets_cfg,
    datasets_obj,
):

    out_dir = os.path.join(
        RAIZ_SAIDA,
        "comparacao_datasets",
    )

    resumos = {}

    for nome_branch in [
        "mobilenet_recplot",
        "effnet_recplot",
    ]:

        resumos[nome_branch] = {}

        for (
            cfg,
            dataset,
        ) in zip(
            datasets_cfg,
            datasets_obj,
        ):

            n_disponivel = min(
                N_AMOSTRAS_COMPARACAO_DATASETS,
                len(dataset),
            )

            df_importancia = (
                importancia_por_banda_dataset(
                    nome_branch,
                    dataset,
                    list(
                        range(n_disponivel)
                    ),
                    cfg["num_classes"],
                    seeds=SEEDS,
                    models_dir=cfg["models_dir"],
                    device=DEVICE,
                )
            )

            df_importancia.to_csv(
                os.path.join(
                    out_dir,
                    f"importancia_"
                    f"{nome_branch}_"
                    f"{cfg['nome']}.csv",
                ),
                index=False,
            )

            df_resumo = (
                resumo_importancia_por_banda(
                    df_importancia
                )
            )

            df_resumo.to_csv(
                os.path.join(
                    out_dir,
                    f"resumo_"
                    f"{nome_branch}_"
                    f"{cfg['nome']}.csv",
                )
            )

            resumos[
                nome_branch
            ][cfg["nome"]] = df_resumo

        nome_a = datasets_cfg[0]["nome"]
        nome_b = datasets_cfg[1]["nome"]

        tabela = (
            comparar_importancia_entre_datasets(
                resumos[nome_branch][nome_a],
                resumos[nome_branch][nome_b],
                nome_a=nome_a,
                nome_b=nome_b,
            )
        )

        tabela.to_csv(
            os.path.join(
                out_dir,
                f"comparacao_"
                f"{nome_branch}_"
                f"{nome_a}_vs_{nome_b}.csv",
            )
        )

        fig = figura_comparacao_bandas(
            tabela,
            nome_a,
            nome_b,
        )

        fig.savefig(
            os.path.join(
                out_dir,
                f"figura_"
                f"{nome_branch}_"
                f"{nome_a}_vs_{nome_b}.png",
            ),
            dpi=150,
        )

        import matplotlib.pyplot as plt

        plt.close(fig)



# ============================================================
# COMPARAÇÃO ENTRE DATASETS — GRUPOS DE DESCRITORES
# ============================================================

def etapa_comparacao_datasets_grupos(datasets_cfg, datasets_obj):
    import matplotlib.pyplot as plt

    partes = []
    for cfg, dataset in zip(datasets_cfg, datasets_obj):
        historico = (
            pd.read_csv(cfg["predicoes_csv"], usecols=["sample", "y_true"])
            .drop_duplicates()
            .sort_values("sample")
            .reset_index(drop=True)
        )
        amostras = pd.DataFrame({
            "sample": range(len(dataset)),
            "y_true": [int(item["label"]) for item in dataset.data],
        })
        if not amostras.equals(historico):
            raise ValueError(f"Imagens ou rótulos de teste divergentes para {cfg['nome']}.")

        for branch in ("mobilenet_recplot", "effnet_recplot"):
            log(f"[GRUPOS V2] {cfg['nome']} | {branch} | {len(dataset)} imagens | {len(SEEDS)} seeds")
            partes.append(importancia_por_grupo_dataset_v2(
                cfg["nome"], branch, dataset, cfg["num_classes"], seeds=SEEDS,
                models_dir=cfg["models_dir"], device=DEVICE,
            ))

    detalhes = pd.concat(partes, ignore_index=True)
    por_seed, geral = resumir_importancia_v2(detalhes)
    _, por_classe = resumir_importancia_v2(detalhes, ("classe_alvo", "nome_classe_alvo"))
    _, por_acerto = resumir_importancia_v2(detalhes, ("correct",))
    tabelas = {
        "resultados_detalhados.csv": detalhes,
        "resumo_por_semente.csv": por_seed,
        "resumo_geral.csv": geral,
        "resumo_por_classe.csv": por_classe,
        "resumo_por_acerto.csv": por_acerto,
        "sensibilidade_preenchimento.csv": comparar_preenchimentos(geral),
    }

    out_dir = Path(RAIZ_SAIDA) / "comparacao_datasets_grupos"
    out_dir.mkdir(parents=True, exist_ok=True)
    principal = geral.loc[geral["preenchimento"].eq("media_fora_cruz") & geral["alvo"].eq("predita")]
    nome_a, nome_b = (cfg["nome"] for cfg in datasets_cfg)
    with TemporaryDirectory(dir=out_dir) as temporario:
        pasta = Path(temporario)
        for nome, tabela in tabelas.items():
            tabela.to_csv(pasta / nome, index=False)
        for branch, resumo in principal.groupby("branch"):
            por_dataset = resumo.set_index("grupo").groupby("dataset")
            comparacao = comparar_importancia_por_grupo_entre_datasets(
                por_dataset.get_group(nome_a), por_dataset.get_group(nome_b), nome_a, nome_b,
            )
            comparacao.to_csv(pasta / f"comparacao_grupos_{branch}_{nome_a}_vs_{nome_b}.csv")
            fig = figura_comparacao_grupos(comparacao, nome_a, nome_b)
            fig.savefig(pasta / f"figura_grupos_{branch}_{nome_a}_vs_{nome_b}.png", dpi=150)
            plt.close(fig)
        for arquivo in pasta.iterdir():
            arquivo.replace(out_dir / arquivo.name)


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # NÃO APAGA NADA.
    # Apenas garante que as pastas existem.
    # --------------------------------------------------------

    criar_estrutura_pastas()

    log("=" * 70)
    log("INICIANDO / RETOMANDO ANÁLISE XAI COMPLETA")
    log("=" * 70)

    log(
        f"Dispositivo utilizado: {DEVICE}"
    )

    # --------------------------------------------------------
    # Carrega datasets
    # --------------------------------------------------------

    datasets_obj = []

    for cfg in DATASETS:

        if (
            not cfg.get("test_dir")
            or not os.path.exists(
                cfg["test_dir"]
            )
        ):

            log(
                f"[ERRO FATAL] test_dir de "
                f"{cfg['nome']} não existe:"
            )

            log(
                f"    {cfg['test_dir']}"
            )

            return

        log(
            f"Carregando dataset "
            f"{cfg['nome']}..."
        )

        datasets_obj.append(
            carregar_dataset(cfg)
        )

    # --------------------------------------------------------
    # PROCESSAMENTO POR DATASET
    # --------------------------------------------------------

    for (
        cfg,
        dataset,
    ) in zip(
        DATASETS,
        datasets_obj,
    ):

        nome = cfg["nome"]

        log(
            f"--- Dataset: {nome} "
            f"({len(dataset)} amostras de teste) ---"
        )

        # ====================================================
        # HEATMAPS
        # ====================================================

        for metodo in METODOS:

            rodar_etapa(
                f"{nome}__heatmaps_exemplo__{metodo}",
                lambda
                cfg=cfg,
                dataset=dataset,
                metodo=metodo:
                    etapa_heatmaps_exemplo(
                        cfg,
                        dataset,
                        metodo,
                    ),
            )

        for metodo in METODOS:

            rodar_etapa(
                f"{nome}__xai_metrics__{metodo}",
                lambda
                cfg=cfg,
                dataset=dataset,
                metodo=metodo:
                    etapa_xai_metrics(
                        cfg,
                        dataset,
                        metodo,
                    ),
            )

        # ====================================================
        # LIMIAR
        # ====================================================

        rodar_etapa(
            f"{nome}__limiar__gradcam",
            lambda cfg=cfg, dataset=dataset: etapa_limiar_v2(cfg, dataset),
        )

        # ====================================================
        # SEED AGGREGATION
        # ====================================================

        for metodo in METODOS_SEED_AGGREGATION:

            rodar_etapa(
                f"{nome}__seed_aggregation__{metodo}",
                lambda
                cfg=cfg,
                dataset=dataset,
                metodo=metodo:
                    etapa_seed_aggregation(
                        cfg,
                        dataset,
                        metodo,
                    ),
            )

        # ====================================================
        # COMPARAÇÃO DE ARQUITETURAS
        # ====================================================

        for metodo in METODOS:

            rodar_etapa(
                f"{nome}__comparacao_arquiteturas__{metodo}",
                lambda
                cfg=cfg,
                dataset=dataset,
                metodo=metodo:
                    etapa_comparacao_arquiteturas(
                        cfg,
                        dataset,
                        metodo,
                    ),
            )

        # ====================================================
        # SANITY CHECK
        # ====================================================

        rodar_etapa(
            f"{nome}__sanity_check",
            lambda cfg=cfg, dataset=dataset:
                etapa_sanity_check(cfg, dataset),
        )

    # ========================================================
    # COMPARAÇÃO ENTRE DATASETS
    # ========================================================

    rodar_etapa(
        "comparacao_datasets",
        lambda:
            etapa_comparacao_datasets(
                DATASETS,
                datasets_obj,
            ),
    )

    # ========================================================
    # COMPARAÇÃO ENTRE DATASETS — GRUPOS DE DESCRITORES
    # ========================================================

    rodar_etapa(
        "comparacao_datasets_grupos",
        lambda:
            etapa_comparacao_datasets_grupos(
                DATASETS,
                datasets_obj,
            ),
    )

    log("=" * 70)

    log(
        "ANÁLISE XAI COMPLETA FINALIZADA."
    )

    log(
        "Confira analise_xai/_checkpoints/ "
        "para saber quais etapas foram concluídas."
    )

    log("=" * 70)


# ============================================================
# EXECUÇÃO
# ============================================================

if __name__ == "__main__":
    main()
