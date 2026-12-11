"""Construye matrices dispersas de BoW y TF-IDF para un libro de Gutenberg."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from scipy.sparse import save_npz
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import spacy

from preprocess import BLOCK_SIZE, iter_blocks, load_book, retained_lemma


OUTPUT_DIR = Path("outputs/checkpoint4")
FIGURES_DIR = Path("figures")
SUMMARY_PATH = Path("vectorizacion_resumen.json")
PLOT_TERM_LIMIT = 150
PCA_SEED = 42


def sentence_corpus(text: str, nlp) -> list[list[str]]:
    """Devuelve en orden los lemas conservados de cada oración no vacía."""
    blocks = iter_blocks(
        text, min(BLOCK_SIZE, nlp.max_length), nlp.max_length, preserve_paragraphs=True
    )
    corpus = []
    for doc in nlp.pipe(blocks, batch_size=8):
        for sentence in doc.sents:
            lemmas = [
                lemma for token in sentence if (lemma := retained_lemma(token)) is not None
            ]
            if lemmas:
                corpus.append(lemmas)
    return corpus


def pretokenized(lemmas):
    """Entrega cada lema al vectorizador como un término indivisible."""
    return lemmas


def vectorize(corpus: list[list[str]]):
    """Devuelve las dos matrices dispersas y sus nombres de columna."""
    count = CountVectorizer(analyzer=pretokenized)
    bow = count.fit_transform(corpus)
    tfidf = TfidfVectorizer(analyzer=pretokenized, vocabulary=count.vocabulary_)
    return bow, tfidf.fit_transform(corpus), count.get_feature_names_out()


def plot_pca(matrix, columns, path: Path, title: str, color: str) -> list[float]:
    """Proyecta los términos seleccionados y guarda su dispersión en 3D."""
    words = matrix.T.tocsr()[columns].toarray()
    pca = PCA(n_components=3, svd_solver="randomized", random_state=PCA_SEED)
    coordinates = pca.fit_transform(words)
    variance = (100 * np.nan_to_num(pca.explained_variance_ratio_)).tolist()

    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(projection="3d")
    axes.scatter(*coordinates.T, s=25, alpha=0.8, color=color, edgecolors="none")
    axes.view_init(elev=23, azim=-60)
    axes.set_title(f"{title} · PCA en 3D\n{len(columns)} términos de mayor frecuencia")
    axes.set_xlabel(f"CP 1 ({variance[0]:.1f} %)")
    axes.set_ylabel(f"CP 2 ({variance[1]:.1f} %)")
    axes.set_zlabel(f"CP 3 ({variance[2]:.1f} %)")
    figure.savefig(path, dpi=150, metadata={"Title": title, "Description": f"{len(columns)} términos"})
    return variance


def matrix_examples(bow, tfidf, terms) -> list[dict]:
    """Muestra la primera oración y la primera con un término repetido."""
    example_rows = [0]
    for index in range(bow.shape[0]):
        if (bow[index].data > 1).any():
            if index != 0:
                example_rows.append(index)
            break

    examples = []
    for index in example_rows:
        row = bow[index]
        entries = sorted(zip(row.indices, row.data), key=lambda pair: (-pair[1], terms[pair[0]]))
        examples.append({
            "documento": index + 1,
            "terminos": [
                {
                    "lema": terms[column],
                    "conteo_bow": int(count),
                    "peso_tfidf": round(float(tfidf[index, column]), 6),
                }
                for column, count in entries[:4]
            ],
        })
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="TXT original de Gutenberg")
    args = parser.parse_args()
    corpus_path = OUTPUT_DIR / "corpus_oraciones.jsonl"
    vocabulary_path = OUTPUT_DIR / "vocabulario.json"
    bow_path = OUTPUT_DIR / "bow.npz"
    tfidf_path = OUTPUT_DIR / "tfidf.npz"
    bow_figure = FIGURES_DIR / "bow_pca_3d.png"
    tfidf_figure = FIGURES_DIR / "tfidf_pca_3d.png"

    try:
        text = load_book(args.input)
        for output in (corpus_path, vocabulary_path, bow_path, tfidf_path,
                       bow_figure, tfidf_figure, SUMMARY_PATH):
            if args.input.resolve() == output.resolve() or (
                output.exists() and output.samefile(args.input)
            ):
                raise ValueError("El TXT original y los archivos de salida deben ser distintos.")

        corpus = sentence_corpus(text, spacy.load("es_core_news_sm"))
        if len(corpus) < 3:
            raise ValueError("El PCA en 3D requiere al menos tres oraciones con lemas.")
        bow, tfidf, terms = vectorize(corpus)
        if len(terms) < 3:
            raise ValueError("El PCA en 3D requiere al menos tres términos distintos.")

        frequencies = np.asarray(bow.sum(axis=0)).ravel()
        columns = sorted(range(len(terms)), key=lambda column: (-frequencies[column], terms[column]))
        columns = columns[:PLOT_TERM_LIMIT]
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        bow_variance = plot_pca(bow, columns, bow_figure, "Bag of Words", "#135b8a")
        tfidf_variance = plot_pca(tfidf, columns, tfidf_figure, "TF-IDF", "#a04724")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with corpus_path.open("w", encoding="utf-8") as output:
            for sentence in corpus:
                output.write(json.dumps(sentence, ensure_ascii=False) + "\n")
        vocabulary_path.write_text(json.dumps(terms.tolist(), ensure_ascii=False) + "\n", encoding="utf-8")
        save_npz(bow_path, bow)
        save_npz(tfidf_path, tfidf)

        summary = {
            "documentos": len(corpus),
            "vocabulario": len(terms),
            "lemas_conservados": int(bow.sum()),
            "bow": {
                "dimensiones": list(bow.shape),
                "elementos_no_cero": bow.nnz,
                "figura": bow_figure.as_posix(),
                "varianza_explicada_pct": [round(value, 4) for value in bow_variance],
            },
            "tfidf": {
                "dimensiones": list(tfidf.shape),
                "elementos_no_cero": tfidf.nnz,
                "figura": tfidf_figure.as_posix(),
                "varianza_explicada_pct": [round(value, 4) for value in tfidf_variance],
            },
            "pca": {
                "componentes": 3,
                "semilla": PCA_SEED,
                "terminos_graficados": len(columns),
                "seleccion": "Frecuencia total de BoW descendente, con desempate por orden lexicográfico.",
            },
            "ejemplos": matrix_examples(bow, tfidf, terms),
        }
        summary_json = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
        SUMMARY_PATH.write_text(summary_json + "\n", encoding="utf-8")
        print(summary_json)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
