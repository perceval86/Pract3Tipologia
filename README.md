# Práctica 3 - Limpieza y análisis de los datos: juegos más vendidos de Steam

Asignatura: M2.851 Tipología y ciclo de vida de los datos (UOC), semestre 2026-1.

## Integrantes del grupo

- Carlos Bello Erla
- Eric Chaume García

## Descripción

Limpieza, validación y análisis del dataset creado en la Práctica 1 (200 de los juegos más vendidos
de la tienda de Steam en España, extraídos con web scraping). Se responde a la pregunta:
**¿qué características de un juego se asocian con que reciba un mayor porcentaje de reseñas positivas?**

Incluye integración/selección, tratamiento de valores perdidos y extremos, un modelo supervisado
(regresión logística y random forest), uno no supervisado (k-means) y un contraste de hipótesis
(juegos gratuitos frente a de pago).

## Archivos del repositorio

| Ruta | Contenido |
|------|-----------|
| `code/analisis.py` | Código completo: limpieza, análisis y gráficas |
| `data/steam_juegos_original.csv` | Datos originales de la Práctica 1 (200 filas, 30 columnas) |
| `data/steam_juegos_final.csv` | Datos finales limpios y analizados (197 filas, 43 columnas) |
| `figures/` | Gráficas generadas por el código (PNG) |
| `results/resultados.json` | Todas las cifras calculadas (las que cita la memoria) |
| `results/resumen_numericas.csv` | Resumen de variables numéricas y sus rangos |
| `requirements.txt` | Librerías necesarias |

## Ejecución

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
.venv\Scripts\activate        # En Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python code/analisis.py
```

El script lee `data/steam_juegos_original.csv` y regenera `data/steam_juegos_final.csv`, las
figuras y `results/resultados.json`. Los resultados son reproducibles (semilla 42).

## Dataset original

- Zenodo DOI: https://doi.org/10.5281/zenodo.23833644
- Licencia: CC BY-NC-SA 4.0
