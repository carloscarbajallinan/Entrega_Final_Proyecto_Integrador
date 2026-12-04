# Manual de Revisión y Ejecución para el Equipo (Grupo 2)
**Curso:** Fundamentos de Programación (662701) — Maestría en Ciencia de Datos para los Negocios (U. de Lima)  
**Entrega Final y Exposición:** Martes 8 de diciembre de 2026, 18:00 horas  
**Integrantes:** Enrique Miranda Valencia · Alvaro Paolo Ruiz · Rodrigo Paredes Espinoza · Carlos Francisco Carbajal Liñan

---

## 1. Cómo Ejecutar el Proyecto en Google Colab (desde cualquier cuenta)

Para que el notebook encuentre automáticamente `datos/bbdd_ventas.csv`, los módulos `.py` y los datos externos en **tu propia cuenta de Google**, sigue estos 3 pasos:

1. Abre el enlace de la carpeta compartida en Google Drive: **`Entrega Final - Proyecto Integrador`**.
2. Haz clic derecho sobre la carpeta (o en los 3 puntos `⋮`) → **Organizar → Agregar acceso directo a Drive** y guárdalo en **Mi unidad** (o dentro de cualquier subcarpeta de tu *Mi unidad*).
3. Dentro de esa carpeta, abre **`Colab_Entrega_Final_Grupo2.ipynb`** con **Google Colab** y haz clic en **Entorno de ejecución → Ejecutar todo**.
   * *Nota:* La primera celda monta tu Drive, localiza automáticamente la carpeta del proyecto sin importar dónde pusiste el acceso directo, instala `requirements.txt` y corre todo de principio a fin (`preparar.py`, `informe.py` y `pytest`).
   * Si prefieres editar o experimentar sin alterar la copia compartida, usa **Archivo → Guardar una copia en Drive**.

---

## 2. Checklist de Revisión Rápida (5 minutos)

Cuando termines de ejecutar el Colab, verifica estos 5 puntos clave que evaluará el docente:

| N.º | Qué revisar | Resultado esperado |
| :-: | :--- | :--- |
| **1** | Limpieza y cuadratura (`preparar.py`) | `340,206` filas comerciales limpias (tras quitar `1,167` duplicados en cero y `158,627` filas de `CONTROL INTERNO` / `INTERCOMPANY`) y venta neta de **`$108,993,179.06`**. |
| **2** | Modelo ML y prevención de fuga (`modelos/`) | Corte temporal estricto al `2024-04-15`. `ROC-AUC` en `X_test` = **`0.7035`** (vs. `0.5000` Dummy), Recall = **`64.05%`**, Lift Top 20% = **`2.06x`** (captura `41.25%` de recompras). |
| **3** | Informe automático (`informe.py`) | Genera `salida/informe_2024-06.md`, `.html`, `respuesta_ia_2024-06.json` y 3 gráficos `.png`. Todas las cifras son verificadas contra pandas. |
| **4** | Pruebas unitarias (`pytest`) | `python -m pytest -q` debe cerrar con **`5 passed`**. |
| **5** | Entregables en `docs/` y ética | Revisar `docs/Informe_Ejecutivo_Grupo2.pdf` (2 págs., sin código), `docs/Exposicion_Proyecto_Final_Grupo2.pdf` (6 slides) y `registro_ia.md` (con reflexión del equipo). |

---

## 3. Guía para la Exposición (Martes 8 de diciembre, 18:00)

Todos los integrantes deben poder responder preguntas sobre cualquier parte del proyecto. Repasemos estos 6 bloques:

1. **Pregunta de negocio:** Predecir qué clientes B2B activos recomprarán en los próximos **7 días** ($H=7$) para priorizar la agenda semanal de preventa.
2. **Fuentes e integración:** `bbdd_ventas.csv` + 4 fuentes externas con instantáneas fechadas (`datos_api/` clima Open-Meteo, `datos_web/` feriados, demografía e indicadores) unidas con `validate="many_to_one"`.
3. **Limpieza e ingeniería de atributos:** Función pura `limpiar_ventas()` + atributos con hipótesis (`atributos_contexto_cliente`, `atributos_ratio_consumo`, `MedianaPorGrupo` que aprende solo en `fit(X_train)`). Descartamos `ipc_bebidas`, `turistas_miles` y fechas absolutas por fuga temporal.
4. **Por qué `ROC-AUC` y `class_weight="balanced"`:** Con 81.14% clase 0 y 18.86% clase 1, el `accuracy` engaña; balancear pesos elevó el Recall de ~5% a **64.05%** y permitió priorizar por deciles (**2.06x Lift** en el Top 20%).
5. **Uso y verificación de IA:** Explicar un ejemplo concreto como **asistente** (detectar fuga / trampa del accuracy) y como **componente** (`verificar_resumen_ia()` cotejando cifras contra pandas y respaldo por plantillas).
6. **Limitaciones y recomendación:** Solo 6 meses de historia (sin estacionalidad de fin de año), faltan costos logísticos/márgenes y quedan 885 facturas con descuento negativo por auditar. Recomendación: enfocar preventa semanal en el **Top 20%** de clientes y auditar devoluciones en **ZONA 05**.
