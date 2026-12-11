"""Normaliza y lematiza un libro en español de Project Gutenberg."""

import argparse
import json
from pathlib import Path
import re

import spacy


GUTENBERG_MARKER = re.compile(
    r"^\*{3}[ \t]*(START|END) OF (?:THE|THIS) PROJECT GUTENBERG "
    r"EBOOK\b[^\n]*?\*{3}[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
BLOCK_SIZE = 8_000
EXAMPLE_LIMIT = 8


def load_book(path: Path) -> str:
    """Lee en UTF-8 y devuelve el cuerpo delimitado por Gutenberg."""
    text = path.read_text(encoding="utf-8-sig")
    markers = list(GUTENBERG_MARKER.finditer(text))
    if [marker[1].upper() for marker in markers] != ["START", "END"]:
        raise ValueError(f"{path} debe contener un marcador START y uno END, en ese orden.")
    start, end = markers
    body = text[start.end():end.start()].strip()
    if not body:
        raise ValueError(f"{path} no contiene texto entre los marcadores de Gutenberg.")
    return body


def iter_blocks(text: str, size: int, max_length: int, *, preserve_paragraphs: bool = False):
    """Divide el cuerpo sin perder caracteres ni partir palabras."""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            paragraph_end = text.rfind("\n\n", start, end)
            if paragraph_end != -1:
                end = paragraph_end + 2
            elif preserve_paragraphs:
                paragraph_end = text.find("\n\n", end - 1)
                end = len(text) if paragraph_end == -1 else paragraph_end + 2
            else:
                while end > start and not text[end - 1].isspace():
                    end -= 1
                if end == start:
                    end = start + size
                    while end < len(text) and not text[end].isspace():
                        end += 1
        if end - start > max_length:
            if preserve_paragraphs:
                raise ValueError("Un párrafo supera el límite de spaCy.")
            raise ValueError("Un bloque supera el límite de spaCy y no se puede dividir por espacios.")
        yield text[start:end]
        start = end


def retained_lemma(token) -> str | None:
    """Aplica el filtro de tokens y devuelve el lema en minúsculas."""
    if token.is_space or token.is_punct or token.is_stop:
        return None
    return token.lemma_.lower()


def lemmatize(text: str, nlp) -> tuple[list[str], dict]:
    """Devuelve los lemas en orden y los conteos previos y posteriores al filtro."""
    lemmas = []
    examples = {}
    initial = 0
    blocks = iter_blocks(text, min(BLOCK_SIZE, nlp.max_length), nlp.max_length)

    for doc in nlp.pipe(blocks, batch_size=8):
        initial += len(doc)
        for token in doc:
            lemma = retained_lemma(token)
            if lemma is None:
                continue
            lemmas.append(lemma)
            if len(examples) < EXAMPLE_LIMIT and token.text.lower() != lemma:
                examples.setdefault(token.text, lemma)

    summary = {
        "tokens_iniciales": initial,
        "tokens_conservados": len(lemmas),
        "tokens_descartados": initial - len(lemmas),
        "ejemplos": [{"original": word, "lema": lemma} for word, lemma in examples.items()],
    }
    return lemmas, summary


def write_results(output: Path, summary_path: Path, lemmas: list[str], summary_json: str) -> None:
    """Escribe un lema por línea y guarda el resumen como JSON."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(f"{lemma}\n" for lemma in lemmas), encoding="utf-8")
    summary_path.write_text(summary_json + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="TXT original de Gutenberg")
    parser.add_argument("--output", required=True, type=Path, help="TXT de lemas")
    args = parser.parse_args()
    summary_path = args.output.with_name(f"{args.output.stem}_resumen.json")

    try:
        text = load_book(args.input)
        paths = [args.input, args.output, summary_path]
        for index, path in enumerate(paths):
            for previous in paths[:index]:
                if path.resolve() == previous.resolve() or (
                    path.exists() and previous.exists() and path.samefile(previous)
                ):
                    raise ValueError("La entrada, la salida y el resumen deben ser archivos distintos.")
        nlp = spacy.load("es_core_news_sm")
        lemmas, summary = lemmatize(text, nlp)
        summary_json = json.dumps(summary, ensure_ascii=False, indent=2)
        write_results(args.output, summary_path, lemmas, summary_json)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(summary_json)


if __name__ == "__main__":
    main()
