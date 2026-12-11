"""Entrena CBOW y Skip-gram con el corpus de oraciones lematizadas del libro."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from gensim.models import Word2Vec
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.decomposition import PCA


CORPUS_PATH = Path("outputs/checkpoint4/corpus_oraciones.jsonl")
EXAMPLE_WORDS = ("caballero", "molino", "escudero")
PLOT_LIMIT = 120
NEIGHBOR_COUNT = 3
PARAMETERS = {
    "vector_size": 50,
    "window": 5,
    "min_count": 3,
    "epochs": 15,
    "seed": 42,
    "workers": 1,
}
MODELS = (("cbow", "CBOW", 0, "#135b8a"), ("skipgram", "Skip-gram", 1, "#a04724"))


def load_corpus(path: Path) -> list[list[str]]:
    """Lee un arreglo JSON de lemas por línea, en el orden original."""
    if not path.is_file():
        raise ValueError(
            f"No se encontró el corpus {path}. Genéralo desde la raíz con "
            'conda run -p "$NLP_ENV" python vectorize.py --input data/don_quijote.txt'
        )

    corpus = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            try:
                sentence = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}, línea {number}: JSON inválido ({error.msg}).") from error
            if not isinstance(sentence, list) or not sentence or any(
                not isinstance(lemma, str) or not lemma.strip() for lemma in sentence
            ):
                raise ValueError(f"{path}, línea {number}: se esperaba un arreglo de lemas no vacío.")
            corpus.append(sentence)

    if not corpus:
        raise ValueError(f"El corpus {path} está vacío.")
    return corpus


def find_neighbors(model: Word2Vec, words) -> tuple[dict, list[str]]:
    """Devuelve los vecinos por coseno y las consultas fuera del vocabulario."""
    neighbors = {}
    missing = []
    for word in words:
        if word not in model.wv:
            missing.append(word)
            continue
        neighbors[word] = [
            {"lema": term, "similitud_coseno": round(float(score), 6)}
            for term, score in model.wv.most_similar(word, topn=NEIGHBOR_COUNT)
        ]
    return neighbors, missing


def plot_pca(model: Word2Vec, terms: list[str], labels: list[str],
             path: Path, title: str, color: str) -> list[float]:
    """Ajusta PCA sobre los vectores elegidos y escribe un PNG en 3D."""
    pca = PCA(n_components=3, svd_solver="full")
    coordinates = pca.fit_transform(model.wv[terms])
    variance = (100 * pca.explained_variance_ratio_).tolist()

    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(projection="3d")
    axes.scatter(*coordinates.T, s=22, alpha=0.65, color=color, edgecolors="none")
    for term in labels:
        x, y, z = coordinates[terms.index(term)]
        axes.scatter(x, y, z, s=42, color=color, edgecolors="white", linewidths=0.8)
        axes.text(x, y, z, f"  {term}", color="#20262d", fontsize=10)
    axes.view_init(elev=23, azim=-60)
    axes.set_title(f"Word2Vec {title} · PCA en 3D\n{len(terms)} lemas del vocabulario común")
    axes.set_xlabel(f"CP 1 ({variance[0]:.1f} %)")
    axes.set_ylabel(f"CP 2 ({variance[1]:.1f} %)")
    axes.set_zlabel(f"CP 3 ({variance[2]:.1f} %)")
    figure.savefig(path, dpi=150)
    return variance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH, help="Corpus JSONL del Checkpoint 4")
    parser.add_argument("--words", nargs="+", default=EXAMPLE_WORDS, help="Lemas para consultar vecinos")
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="Raíz de las salidas")
    args = parser.parse_args()

    try:
        corpus = load_corpus(args.corpus)
        frequencies = Counter(lemma for sentence in corpus for lemma in sentence)
        if sum(count >= PARAMETERS["min_count"] for count in frequencies.values()) < 3:
            raise ValueError("El PCA requiere al menos tres lemas que alcancen min_count=3.")

        models = {
            key: Word2Vec(sentences=corpus, sg=sg, **PARAMETERS)
            for key, _, sg, _ in MODELS
        }
        common = set(models["cbow"].wv.key_to_index) & set(models["skipgram"].wv.key_to_index)
        labels = [term for term in EXAMPLE_WORDS if term in common]
        ranked = sorted(common.difference(labels), key=lambda term: (-frequencies[term], term))
        terms = labels + ranked[:PLOT_LIMIT - len(labels)]

        figures_dir = args.output_dir / "figures"
        summary_path = args.output_dir / "outputs/distribucional_resumen.json"
        figures_dir.mkdir(parents=True, exist_ok=True)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        results = {}
        for key, title, sg, color in MODELS:
            model = models[key]
            neighbors, missing = find_neighbors(model, args.words)
            for word in missing:
                print(f"{title}: «{word}» está fuera del vocabulario.", file=sys.stderr)
            figure = Path(f"figures/word2vec_{key}_pca_3d.png")
            variance = plot_pca(model, terms, labels, args.output_dir / figure, title, color)
            results[key] = {
                "sg": sg,
                "vocabulario": len(model.wv),
                "figura": figure.as_posix(),
                "varianza_explicada_pct": [round(value, 4) for value in variance],
                "vecinos": neighbors,
                "fuera_del_vocabulario": missing,
            }

        summary = {
            "corpus": args.corpus.as_posix(),
            "oraciones": len(corpus),
            "lemas_totales": frequencies.total(),
            "lemas_distintos": len(frequencies),
            "parametros": PARAMETERS,
            "vocabulario_comun": len(common),
            "pca": {
                "componentes": 3,
                "terminos_graficados": len(terms),
                "etiquetas": labels,
                "seleccion": "Lemas de ejemplo y términos comunes por frecuencia descendente, "
                "con desempate lexicográfico.",
            },
            "modelos": results,
        }
        summary_json = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
        summary_path.write_text(summary_json + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(summary_json)


if __name__ == "__main__":
    main()
