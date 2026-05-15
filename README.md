# Practica2_pt1 — Modelado

Notebook de modelado end-to-end para detección de impago en préstamos. Construido sobre los artefactos de preprocesamiento y filtrado de Práctica 1.

---

## Estructura del repositorio

```
Practica2_pt1/
├── data/filtered/
│   ├── X_train_filtered.pkl
│   ├── X_test_filtered.pkl
│   ├── y_train_filtered.pkl
│   └── y_test_filtered.pkl
├── models/
│   ├── practica2_model.pkl
│   └── feature_schema.json
├── src/
│   ├── filtering/
│   │   └── practica1_filtering.py
│   └── preprocessing/
│       └── practica1_preprocessing.py
├── practica2_notebook.ipynb
└── README.md
```

> Los splits de `data/filtered/` se generaron aplicando `preprocessor.pkl` y `filter.pkl`
> (artefactos de Práctica 1) sobre `variables_withExperts.xlsx`. No se vuelven a
> fitear en este notebook.

---

## Qué hace el notebook

El notebook `practica2_notebook.ipynb` ejecuta de principio a fin:

### Sección 1.1 — Optimización con Optuna

Optimización de hiperparámetros de LightGBM y XGBoost usando Optuna con TPE sampler y HyperbandPruner. La métrica objetivo es Log Loss, que penaliza simultáneamente mala calibración y mala discriminación. Cada modelo se entrena dos veces: con y sin balanceo de clases, para comparar el efecto sobre la calibración. El modelo ganador es **LightGBM sin balanceo** (Log Loss 0.4567, ROC-AUC 0.7053, ECE 0.0043).

### Sección 1.2 — Calibración

Diagnóstico de calibración del modelo ganador. Con ECE = 0.0043 el modelo ya está bien calibrado, por lo que se decide no aplicar calibración adicional (sigmoid ni isotonic). Se verifica con datos que ninguno de los dos métodos mejora las métricas.

### Sección 1.3 — Incertidumbre y derivación a agente

Se construye un intervalo de probabilidad `[p_low, p_high]` por predicción usando Conformal Prediction (split-conformal con Mondrian). La anchura del intervalo mide cuánto se fía el modelo de su propia predicción.

> **Nota sobre el umbral de derivación:** El enunciado propone 0.2. La anchura
> mínima de los intervalos conformales sobre test es 0.35, por lo que ese umbral
> deriva el 100% de los casos al agente. Se usa **0.65** (P75 de la distribución
> de anchuras sobre test), que produce un reparto **81.3% auto / 18.7% agente**.
> Los casos derivados concentran la mayoría de defaults, lo que valida la política.

### Sección 1.4 — Persistencia

Guarda `practica2_model.pkl` en `models/`: un objeto con métodos `predict`, `predict_proba` y `predict_interval`. Este artefacto lo consume el Repo 2 (API).

---

## Requisitos

- Python 3.12
- [`uv`](https://github.com/astral-sh/uv)

---

## Instalación y ejecución

```bash
# Instalar dependencias
uv sync

# Abrir el notebook
uv run jupyter notebook practica2_notebook.ipynb
```

El notebook debe ejecutarse con **Run All** desde el principio. Las celdas de Optuna tardan varios minutos (50 trials por study, 4 studies en total).

---

## Artefactos generados

Al final del notebook se generan:

- `models/practica2_model.pkl` — modelo final con intervalos conformales
- `models/feature_schema.json` — esquema de features del modelo

---

## Reproducibilidad

`random_state = 42` fijado en todos los estimadores y en Optuna.
Las dependencias exactas están congeladas en `uv.lock`; ejecutar `uv sync` garantiza el mismo entorno.
