# Proyecto Final Integrador — Fundamentos de Programación (662701)
**Maestría en Ciencia de Datos para los Negocios (MCDN) — Universidad de Lima**  
**Caso Empresarial:** Distribuidora de Bebidas Embotelladas — Panamá (Enero – Junio 2024)

---

## 1. Pregunta de Negocio y Decisión que Apoya
* **Pregunta de negocio:** ¿Qué clientes comerciales activos tienen mayor probabilidad de realizar una recompra en los próximos **7 días** ($H = 7$) y cuáles presentan riesgo de inactividad?
* **Decisión que apoya:** Priorizar la agenda semanal de preventa y retención comercial sobre el **top 20% de clientes** con mayor propensión (capturando el **41.25%** de las recompras reales, **Lift 2.06x**), además de focalizar auditorías operativas en zonas deficitarias (`ZONA 05`).

---

## 2. Diagrama del Proceso

```text
datos/bbdd_ventas.csv (500,000 filas) ──┐
datos_api/ (Clima Open-Meteo) ──────────┼──► preparar.py ──► modelos/pipeline_recompra_clientes.joblib
datos_web/ (Feriados, Demografía, IPC) ─┘    (extraccion + transformaciones + atributos)
                                                        │
                                                        ▼
                                            salida/cohorte_clientes.csv + metricas_modelo.json
                                                        │
                                                        ▼
                                            informe.py (insights.py) ──► salida/informe_<mes>.md / .html / .png
```

---

## 3. Instalación y Ejecución Paso a Paso

Desde una sesión nueva de Google Colab (o entorno local Python 3.11+):

```bash
pip install -r requirements.txt
python preparar.py --config config.json
python informe.py --mes 2024-06
python -m pytest -q
```

* Para ejecutar el informe sin llamadas a API externa (usando únicamente plantillas deterministas verificadas):
  ```bash
  python informe.py --mes 2024-06 --sin-ia
  ```
* Para abrir y ejecutar el informe interactivo: abrir `informe.ipynb` y ejecutar **Entorno de ejecución → Reiniciar y ejecutar todo**.

---

## 4. Qué Produce Cada Script y Dónde lo Guarda

| Script / Módulo | Función | Archivos Generados |
| :--- | :--- | :--- |
| `preparar.py` | Limpia 500,000 filas (`340,206` comerciales, `$108,993,179.06`), integra 4 fuentes externas, arma cohorte anti-fuga (`2024-04-15`), ejecuta CV + `GridSearchCV` y evalúa `X_test`. | `modelos/pipeline_recompra_clientes.joblib`, `modelos/versiones.json`, `salida/cohorte_clientes.csv`, `salida/metricas_modelo.json`, `salida/resumen_limpieza.json`, `salida/preparar.log` |
| `informe.py` | Calcula hallazgos cuantificados y comparados para el `--mes` indicado, redacta resumen con IA verificada (o plantilla) y genera gráficos. | `salida/informe_<mes>.md`, `salida/informe_<mes>.html`, `salida/respuesta_ia_<mes>.json`, `salida/grafico_*.png`, `salida/informe.log` |
| `tests/test_proyecto.py` | Valida limpieza, no-mutación, anti-fuga temporal, `MedianaPorGrupo`, verificación de cifras IA y predicción del `.joblib`. | Resultado `pytest` en consola (`5 passed`) |

---

## 5. Fuentes de Datos y Condiciones de Uso

1. **Base transaccional interna:** `datos/bbdd_ventas.csv` (500,000 registros de enero a junio 2024, uso académico interno del equipo).
2. **Clima diario de Panamá (API):** Open-Meteo Archive API (`datos_api/open_meteo_panama_2024.json` y `.csv`), consultada el `2026-11-16`, licencia abierta CC-BY 4.0.
3. **Calendario de feriados de Panamá (Web Scraping):** `datos_web/feriados_panama_2024.html` y `.csv`, instantánea fechada el `2026-11-16`.
4. **Demografía por provincia/zona (Web Scraping):** `datos_web/demografia_zonas_panama_2024.html` y `.csv`, instantánea fechada el `2026-11-16`.
5. **Indicadores mensuales de turismo e IPC (Web Scraping):** `datos_web/indicadores_mensuales_panama_2024.html` y `.csv`, instantánea fechada el `2026-11-16` *(excluidos del modelo predictivo para evitar fuga temporal)*.

---

## 6. Configuración Segura de Claves de API

**No se incluyen claves en el código ni en `config.json`.**  
Si se desea activar la redacción asistida por Gemini en `informe.py`:
* **En Google Colab:** agregar el secreto `GEMINI_API_KEY` (ícono de llave) y cargarlo con `os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")`.
* **En terminal local:** definir la variable de entorno `GEMINI_API_KEY`. Si no está configurada, `informe.py` usa automáticamente el generador determinista por plantillas verificadas.

---

## 7. Integrantes del Equipo (Grupo 2)
* Enrique Miranda Valencia
* Alvaro Paolo Ruiz
* Rodrigo Paredes Espinoza
* Carlos Francisco Carbajal Liñan
