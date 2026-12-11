# Guión de Exposición — Proyecto Final Integrador (Grupo 2)
**Curso:** Fundamentos de Programación (662701) — Maestría en Ciencia de Datos para los Negocios (U. de Lima)  
**Caso:** Distribuidora de Bebidas Embotelladas — Panamá (Enero – Junio 2024)  
**Duración total:** 7 minutos de exposición (~1 min 45 s por integrante) + 4 minutos de preguntas  
**Integrantes:** Enrique Miranda · Alvaro Paolo Ruiz · Rodrigo Paredes · Carlos Carbajal

---

## 1. En palabras simples: ¿Qué hicimos en este trabajo?

Antes de pasar al guion, esta es la idea central que todo el equipo debe tener clara:

> *"Tomamos un archivo crudo con 500,000 filas de ventas de una distribuidora de bebidas en Panamá, lo limpiamos automáticamente quitando errores y movimientos internos (quedándonos con 340,206 ventas reales por $108.99 millones), lo cruzamos con datos externos de clima, feriados y demografía, y construimos un sistema reproducible en Python que predice qué clientes volverán a comprar en los próximos 7 días. Gracias a eso, el equipo comercial puede enfocarse en el Top 20% de clientes con mayor puntaje y capturar el 41.25% de todas las recompras con solo una quinta parte del esfuerzo."*

---

## 2. Reparto de Láminas y Tiempos (7 minutos)

| Integrante | Láminas asignadas | Tiempo | Enfoque principal |
| :--- | :--- | :---: | :--- |
| **1. Enrique Miranda** | **Lámina 1 y Lámina 2** | 1 min 30 s | Portada, problema de negocio y decisión comercial |
| **2. Alvaro Paolo Ruiz** | **Lámina 3 y Lámina 4** | 1 min 50 s | Arquitectura, 5 fuentes, anti-fuga, scripts CLI y `pytest` |
| **3. Rodrigo Paredes** | **Lámina 5 y Lámina 6** | 1 min 55 s | Hallazgos comerciales y resultados del modelo (Lift / ROC-AUC) |
| **4. Carlos Carbajal** | **Lámina 7 y Lámina 8** | 1 min 45 s | Uso verificado de IA, limitaciones y recomendación final |

---

## 3. Guión Lámina por Lámina (basado en el PPT)

### LÁMINA 1 — Portada *(Enrique Miranda · 20 s)*
* **Qué dice la lámina:** Título (*Predicción de Recompra B2B a 7 Días y Pipeline Reproducible de Insights*), caso Distribuidora Panamá y nombres del Grupo 2.
* **Qué decir:**
  > *"Buenas noches profesor y compañeros. Somos el Grupo 2 —Enrique, Alvaro, Rodrigo y Carlos— y hoy presentamos nuestro Proyecto Final Integrador: un pipeline reproducible de datos e inteligencia artificial aplicado a una distribuidora de bebidas embotelladas en Panamá durante el primer semestre de 2024."*

---

### LÁMINA 2 — Contexto y Pregunta de Negocio *(Enrique Miranda · 1 min 10 s)*
* **Título de acción en lámina:** *Solo el 18.86% de la cartera recompra semanalmente: priorizar preventa es clave.*
* **Cifras visibles:** `49,970` clientes activos | `18.86%` tasa de recompra a 7 días (`9,424` clientes) | `$108.99M` venta neta comercial.
* **Qué decir:**
  > *"Partimos de una pregunta concreta de negocio: ¿qué clientes activos tienen mayor probabilidad de hacernos un nuevo pedido en los próximos 7 días y quiénes están en riesgo de dejar de comprar?*  
  > *Como ven en los indicadores, de casi 50 mil clientes activos al corte de abril, solo el 18.86% vuelve a comprar en una semana. Si la fuerza de ventas visita a todos por igual, pierde tiempo y dinero. Nuestro modelo busca apoyar tres decisiones: primero, armar la agenda semanal de preventa enfocada en el Top 20% con mayor probabilidad; segundo, activar retención temprana cuando un cliente supera los 21 días sin comprar; y tercero, detectar zonas con problemas operativos."*

---

### LÁMINA 3 — Fuentes de Datos y Arquitectura del Pipeline *(Alvaro Paolo Ruiz · 1 min 00 s)*
* **Título de acción en lámina:** *Cinco fuentes integradas en un pipeline modular sin fuga temporal ni rutas fijas.*
* **Qué muestra la lámina:** Diagrama de 4 bloques (`extraccion.py` → `transformaciones.py` → `preparar.py` → `informe.py`) y caja inferior de blindaje contra Data Leakage.
* **Qué decir:**
  > *"Para lograr que esto no sea un análisis aislado, construimos un pipeline modular en 4 etapas.*  
  > *Primero, en `extraccion.py`, unimos la base interna de 500 mil registros con 4 fuentes externas guardadas en instantáneas fechadas: clima diario de Panamá vía API Open-Meteo, y tres scrapers web de feriados, demografía por zona e indicadores mensuales, validando cada cruce con `many_to_one`.*  
  > *Segundo, en `transformaciones.py`, encapsulamos la limpieza: eliminamos 1,167 filas fantasma duplicadas en cero y 158,627 movimientos internos (`CONTROL INTERNO` e `INTERCOMPANY`), quedando con exactamente 340,206 ventas comerciales reales y $108.99 millones.*  
  > *Tercero, en `preparar.py`, construimos la cohorte cuidando cero fuga de información: para predecir la semana posterior al 15 de abril, el modelo solo mira compras anteriores al 15 de abril, descartamos variables publicadas a mes cerrado como el IPC o turismo, y nuestro transformador propio `MedianaPorGrupo` aprende únicamente con los datos de entrenamiento."*

---

### LÁMINA 4 — Reproducibilidad y Calidad de Ingeniería *(Alvaro Paolo Ruiz · 50 s)*
* **Título de acción en lámina:** *Todo el proyecto corre en 4 comandos desde Colab o terminal con 5/5 pruebas aprobadas.*
* **Qué muestra la lámina:** Bloque oscuro con los 4 comandos CLI (`pip install`, `preparar.py`, `informe.py`, `pytest`) + controles automáticos.
* **Qué decir:**
  > *"Siguiendo las buenas prácticas del curso, separamos los notebooks explicativos de los scripts operativos. Cualquier persona puede clonar el proyecto o abrir el Colab y ejecutar todo en 4 comandos: instalar `requirements.txt`, correr `preparar.py --config config.json` para entrenar y guardar el modelo y su log, correr `informe.py --mes 2024-06` para generar reportes y gráficos, y correr `pytest`, donde nuestras 5 pruebas automatizadas verifican limpieza, anti-fuga, nuestro transformador propio y la verificación de cifras."*

---

### LÁMINA 5 — Hallazgos Comerciales (Ene–Jun 2024) *(Rodrigo Paredes · 55 s)*
* **Título de acción en lámina:** *Cervezas (65.9%) y Top 2 Zonas (86.3%) sostienen el ingreso; junio cayó -23.5%.*
* **Qué muestra la lámina:** Gráficos de evolución mensual (pico en marzo `$28.32M` y caída a `$6.23M` en junio) y barras de líneas y zonas.
* **Qué decir:**
  > *"En el análisis descriptivo generado automáticamente por `informe.py`, encontramos tres hallazgos comerciales claros:*  
  > *Primero, la venta tuvo un pico en marzo de 28.3 millones, pero cayó fuerte en el segundo trimestre hasta cerrar junio en 6.23 millones, un 23.5% menos que mayo.*  
  > *Segundo, Cervezas es el motor financiero con el 65.9% del ingreso, seguida de Bebidas Carbonatadas con 25.5%.*  
  > *Tercero, hay una altísima concentración territorial: solo Zona 3 y Zona 1 explican el 86.3% de las ventas, mientras que Zona 5 cerró el semestre en negativo (-$1,615) porque las Notas de Crédito y devoluciones superaron a su facturación."*

---

### LÁMINA 6 — Resultados del Modelo y Deciles de Lift *(Rodrigo Paredes · 1 min 00 s)*
* **Título de acción en lámina:** *El modelo supera en +20.35 pts al azar y captura 41.25% de recompras en el Top 20%.*
* **Qué muestra la lámina:** Gráfico de Lift por deciles (`2.45x` en decil 1) + tabla comparativa frente a `DummyClassifier`.
* **Qué decir:**
  > *"Al pasar al modelo predictivo de regresión logística balanceada, obtuvimos un ROC-AUC de 0.7035 en el conjunto de prueba —que nunca se tocó durante el entrenamiento—, superando en más de 20 puntos al azar y logrando un Recall del 64.05% sobre los clientes que sí recompran.*  
  > *Pero lo más útil para gerencia está en el gráfico de deciles: si ordenamos a los clientes de mayor a menor probabilidad, el Decil 1 tiene un Lift de 2.45 veces el promedio, y si el equipo comercial atiende solo al Top 20% (Deciles 1 y 2), logra capturar el 41.25% de todas las recompras reales del negocio."*

---

### LÁMINA 7 — Uso Crítico y Verificado de IA *(Carlos Carbajal · 55 s)*
* **Título de acción en lámina:** *La IA acelera código y redacción, pero las aserciones y el código verifican toda cifra.*
* **Qué muestra la lámina:** Dos tarjetas: Ejemplo 1 (IA como asistente: Trampa del Accuracy) y Ejemplo 2 (IA como componente: `insights.py`).
* **Qué decir:**
  > *"En nuestro proyecto usamos la IA de dos formas, siempre bajo verificación humana y de código.*  
  > *Como asistente, un error típico que detectamos fue la 'trampa del accuracy': al haber 81% de clientes que no recompran y 19% que sí, la IA optimizó inicialmente por accuracy y reportó 81.7%, pero al revisar la matriz de confusión vimos que predecía casi puro cero y su Recall era apenas 5%. Lo corregimos aplicando `class_weight='balanced'` y optimizando por `roc_auc`, subiendo el Recall a 64%.*  
  > *Como componente dentro de `informe.py`, nunca enviamos nombres ni códigos de clientes a la IA; solo mandamos agregados en JSON y nuestra función `verificar_resumen_ia()` revisa cada número que redacta la IA contra la tabla real de pandas. Si detecta una cifra inventada o no hay clave, activa automáticamente plantillas deterministas."*

---

### LÁMINA 8 — Limitaciones y Recomendación Final *(Carlos Carbajal · 50 s)*
* **Título de acción en lámina:** *Implementar preventa semanal guiada por deciles (Top 20%) y auditar ZONA 05.*
* **Qué muestra la lámina:** Limitaciones (solo 1 semestre, sin costos de flete/margen, 885 descuentos negativos) vs. 2 Acciones concretas.
* **Qué decir:**
  > *"Para cerrar, somos transparentes con tres limitaciones: la base cubre solo 6 meses (sin estacionalidad de fin de año), no contamos con costos logísticos ni márgenes por producto, y existen 885 facturas con descuento negativo que deben validarse con Finanzas.*  
  > *Nuestra recomendación concreta para la gerencia es doble: primero, correr `preparar.py` al cierre de cada semana y entregar a preventa la lista priorizada del Top 20% de clientes para capturar el 41.25% de las recompras; y segundo, auditar inmediatamente las Notas de Crédito de Zona 5 antes de lanzar nuevas promociones. Muchas gracias, quedamos atentos a sus preguntas."*

---

## 4. Respuestas Rápidas para la Ronda de Preguntas (4 minutos)

* **¿Por qué no usaron `accuracy` como métrica principal?**  
  *Respuesta:* Porque las clases están desbalanceadas (81.14% no recompra vs. 18.86% sí recompra). Un modelo que siempre dice "no compra" tendría 81.14% de accuracy sin servir para el negocio. Por eso usamos `class_weight="balanced"` y `ROC-AUC` (`0.7035`) junto con el **Lift por deciles**.
* **¿Cómo garantizan que no hay fuga de información (Data Leakage)?**  
  *Respuesta:* En dos niveles: 1) **Temporal**: cortamos al `2024-04-15`; todo atributo $X$ usa facturas $\le$ corte y el objetivo $y$ mira $(t_{\text{corte}}, t_{\text{corte}}+7]$, descartando variables de mes cerrado (`ipc_bebidas`, `turistas_miles`). 2) **Estadística**: `SimpleImputer`, `OneHotEncoder` y `MedianaPorGrupo` hacen `fit` solo sobre `X_train` dentro de `StratifiedKFold`, y `X_test` se evalúa una sola vez al final.
* **¿Qué pasa si `informe.py` no tiene internet o la IA inventa un número?**  
  *Respuesta:* `verificar_resumen_ia()` extrae todas las cifras del texto generado y las coteja contra las cifras permitidas del diccionario de hallazgos. Si alguna no coincide (o no hay API key), el sistema cae automáticamente a `redactar_plantilla_determinista()` para que el informe siempre salga sin cifras alucinadas.
* **¿Por qué `ZONA 05` tiene venta neta negativa (`-$1,615.45`)?**  
  *Respuesta:* Porque en ese territorio el monto de Notas de Crédito / devoluciones registradas superó a la facturación bruta del semestre (`$5,924.22` en devoluciones vs. `$4,308.77` en ventas).
