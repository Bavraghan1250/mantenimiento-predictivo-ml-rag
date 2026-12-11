# Mantenimiento Predictivo Industrial y Asistencia Técnica Inteligente (ML + RAG)

Proyecto Integrador de Ingeniería de Ciencia de Datos e Inteligencia Artificial (VIII Ciclo) gestionado bajo marco ágil **Scrum**.

## Arquitectura de la Solución
1. **Ingeniería Temporal sin Data Leakage (`/src`, `/notebooks`):** Etiquetado de falla operativa a 72 horas (Y_72h), ventanas móviles (6h, 12h, 24h), partición cronológica con embargo de 72h y depuración iterativa de multicolinealidad (VIF < 5.0, reduciendo de 77 a 57 variables).
2. **Modelado Predictivo Comparativo y Optimización Financiera (`/models`, `/reports`):** Contraste entre Regresión Logística Clásica (statsmodels, Odds Ratios) y Regresión Logística Regularizada (Elastic Net + class_weight='balanced'). Selección del modelo ganador con umbral financiero óptimo tau* = 0.6100 (C_FN = $1,800 USD/h vs. C_FP = $150 USD), logrando un ahorro neto de $293,700 USD en el trimestre de prueba.
3. **Sistema RAG sobre Manuales Técnicos PDF (`/docs_pdf`, `/models/rag_index`):** Extracción con PyMuPDF, segmentación con metadatos, embeddings multilingües (paraphrase-multilingual-MiniLM-L12-v2) e indexación vectorial en **FAISS** activada condicionalmente cuando P(Y=1|X) >= 0.6100.
4. **Consola Interactiva SCADA (`/src/app.py`):** Interfaz visual de diagnóstico en tiempo real con medidores de riesgo y órdenes de intervención técnica citadas.

## Estructura del Repositorio
- `data/`: Datasets crudos ligeros y metadata de variables seleccionadas (VIF < 5).
- `docs_pdf/`: Manuales técnicos oficiales en PDF por familia de activo.
- `models/`: Modelo ganador (.pkl), escalador, configuración de umbral e índice FAISS.
- `notebooks/`: Notebooks de EDA, entrenamiento comparativo y evaluación RAG.
- `reports/`: Tablas de métricas, curvas ROC/PR/Calibración y evaluación de casos RAG.
- `src/`: Código fuente modular e interfaz SCADA.
- `requirements.txt`: Dependencias del proyecto.

## Autores
- **Valeria Milla Velásquez** — Lead Data & AI Engineer
- **Alexander Martínez Flores** — Product Owner & Data / AI Engineer
