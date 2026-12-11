# Checkpoint 3 · Normalización y Lematización

**Ricardo Arturo Zermeño Saracho** · Procesamiento de Lenguaje Natural

El objetivo es cargar un libro en formato TXT y generar una versión lematizada en español, con un resumen que permita comprobar cuántos tokens se conservan y cuántos se descartan.

Se utilizó *Don Quijote*, de Miguel de Cervantes Saavedra. El TXT original de la edición 2000 se incluye en `data/don_quijote.txt`. [Project Gutenberg](https://www.gutenberg.org/ebooks/2000)

La secuencia de limpieza sigue el [cuaderno de Normalización y Lematización de Hybridge](https://hub.hybridge.education/doc/3-normalizacion-y-lematizacion-khLAJqKCnV).

## Preparar el entorno

Desde la raíz del repositorio, para crear el entorno dedicado por primera vez con Anaconda o Conda, ejecuta:

```bash
conda create --yes --prefix ./.conda/envs/nlp-checkpoint3 python=3.11.18 pip
conda run --prefix ./.conda/envs/nlp-checkpoint3 python -m pip install -r requirements.txt
```

`requirements.txt` fija las versiones del entorno verificado, incluida la versión de spaCy (`3.8.21`). El modelo español (`es_core_news_sm 3.8.0`) se instala desde su wheel oficial, fijado por URL y SHA-256. La instalación requiere acceso a los canales de Conda, a PyPI y a GitHub. [Publicación oficial del modelo](https://github.com/explosion/spacy-models/releases/tag/es_core_news_sm-3.8.0)

## Ejecutar el procesamiento

Con el entorno dedicado ya preparado, comprueba las dependencias y ejecuta el script desde la raíz:

```bash
conda run --prefix ./.conda/envs/nlp-checkpoint3 python -m pip check
conda run --prefix ./.conda/envs/nlp-checkpoint3 python -c "import spacy; nlp = spacy.load('es_core_news_sm'); print(spacy.__version__, nlp.meta['version'])"
conda run --prefix ./.conda/envs/nlp-checkpoint3 python preprocess.py --input data/don_quijote.txt --output outputs/don_quijote_lemas.txt
```

El comando genera `outputs/don_quijote_lemas.txt` con un lema por línea. También imprime el resumen y lo guarda en `outputs/don_quijote_lemas_resumen.json`. Ambos archivos son regenerables.

## Pasos y conteo

1. Leer el TXT en UTF-8, tomar el cuerpo entre los marcadores `START` y `END` de Project Gutenberg y recortar el espacio exterior del cuerpo. El programa informa un error antes de procesar si falta un marcador, está duplicado o los marcadores están invertidos.
2. Dividir el cuerpo en bloques de hasta 8 000 caracteres típicamente, dando prioridad a los límites de párrafo y usando espacios como alternativa. Ante una palabra más larga, se extiende el bloque hasta el siguiente espacio dentro del límite de spaCy.
3. Tokenizar los bloques con `nlp.pipe` y el modelo completo en español para obtener los lemas con el contexto de cada bloque.
4. Descartar los tokens marcados por spaCy como espacios, puntuación o palabras vacías. Guardar el lema de cada token conservado en minúsculas, manteniendo las tildes y el orden.

El total inicial es la suma de los tokens de spaCy en todos los bloques después del recorte al cuerpo del libro. Incluye la puntuación y los espacios que spaCy representa como tokens. El total conservado equivale al número de líneas de la salida, incluso si el modelo devuelve un lema compuesto como `armar él`. El total descartado es la diferencia. El resumen incluye hasta ocho ejemplos con formas originales distintas cuyo lema difiere al ignorar las mayúsculas.

## Verificación

El libro completo se procesó en 285 bloques. Se comprobó que los bloques reconstruyen el cuerpo del libro, que los conteos concuerdan con la tokenización y la salida, y que el SHA-256 del TXT original sigue siendo el mismo.

| Tokens iniciales | Conservados | Descartados |
| ---: | ---: | ---: |
| 481 959 | 146 098 | 335 861 |

| Forma en el libro | Lema |
| --- | --- |
| graciosa | gracioso |
| sucedió | suceder |
| salió | salir |
| molinos | molino |

La prueba controlada con `Las NIÑAS cantaron en el jardín.`, seguida de una línea en blanco y `¡Qué canción!`, produjo `niñas`, `cantar`, `jardín` y `canción` en ese orden. El resumen registró 12 tokens iniciales, 4 conservados y 8 descartados. También se comprobó que la CLI rechaza los marcadores ausentes o invertidos antes de escribir resultados y que rechaza una ruta de salida igual a la entrada.

La carga del modelo y `pip check` pasaron en el entorno dedicado. Se cotejaron las versiones congeladas con las instaladas y el SHA-256 del wheel con el publicado. La comprobación de descarga desde la terminal quedó pendiente porque el entorno no pudo resolver `github.com`.
