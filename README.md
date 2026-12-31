# Prácticas de Panificación, batidos y masas (Cereales) · Universidad de Burgos

Herramientas para las prácticas de laboratorio del Grado en Ciencias Gastronómicas.

Prof. Kerly Palacios · Departamento de Biotecnología y Ciencias de los Alimentos

**Acceso:** https://kerlypt05.github.io/UBU_Practicas_Cccias/ · las páginas piden la clave del espacio de prácticas, que se publica en UBUVirtual.

| Paso | Recurso | Práctica | Carpeta |
|---|---|---|---|
| | Prácticas Cereales: portada y cuatro páginas interactivas (panificación; masa corta, choux y hojaldre; batidos; pasta fresca) | Panificación, batidos y masas (Cereales) | `practicas-cereales/` |
| 1 | Análisis de la miga (aplicativo de Colab) | PR-3 · Bizcochos de espuma | `pr3-miga/` |
| 2 | Simulación teórica vs datos experimentales (simulador) | PR-3 · Bizcochos de espuma | `pr3-espumas/` |
| 1 | Aplicativo de panificación: análisis de la miga (Colab) | Práctica 1 · Panificación | `p1-pan-miga/` |

El material de apoyo a las clases teóricas está en otro espacio, con su propia clave: https://kerlypt05.github.io/UBU_Docencia_Ccias/

## Organización

- Cada recurso tiene su carpeta con una página de acceso (`index.html`); el simulador, además, `simulador.html`. La guía del aplicativo de miga (PDF) y el libro de registro (Excel) van dentro de su página de acceso.
- Las páginas están **cifradas** (AES-256-GCM con clave derivada por PBKDF2). Las fuentes en claro se conservan fuera del repositorio.
- El código del aplicativo de miga (`pr3-miga/aplicativo_analisis_alveolar_PR3.py`), su cuaderno de Colab y `version.json` quedan **abiertos**: el cuaderno los descarga desde aquí al ejecutarse.
- El aplicativo de panificación (`p1-pan-miga/`) es un cuaderno autónomo, con todo el código dentro y **abierto**: la tarjeta del panel lo abre directamente en Colab, sin página de acceso propia, guía ni libro de registro. Para actualizarlo basta con sustituir el `.ipynb` (mismo nombre). Versión publicada: P1-1.0 (15/12/2026).
- `practicas-cereales/` es un recurso común para distintos grupos: la portada (`index.html`) da acceso a una carpeta por práctica. Cada página es autónoma, con sus gráficas y vídeos dentro. Versión publicada: 1.0 (31/12/2026).
- `assets/logo_ubu.png`: logo de la Universidad de Burgos.

## Mantenimiento

- **Cifrar o cambiar la clave:** `python3 herramientas/cifrar_paginas.py --fuentes CARPETA_FUENTES/practicas --salida . --clave "CLAVE" --tema azul`
- **Panel y Prácticas Cereales:** el mismo comando con `--materia "Panificación, batidos y masas (Cereales)"`, que cambia el nombre de la pantalla de acceso.
- **Actualizar la guía o el libro de registro del aplicativo de miga:** sustituir `practicas/pr3-miga/descargas/*.pdf` y `*.xlsx` en la carpeta de fuentes (mismo nombre), ejecutar `python3 _generar_paginas.py` y volver a cifrar.
- **Nueva versión del aplicativo de miga:** ver `pr3-miga/CHANGELOG.md` (el código no se cifra). Versión publicada: 1.1 (06/11/2026).

Requisito: Python 3 con `pip install cryptography`.
