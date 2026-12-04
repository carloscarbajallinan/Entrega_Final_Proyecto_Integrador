# -*- coding: utf-8 -*-
"""Módulo de cálculo de hallazgos de negocio, gráficos e integración verificada con IA.

Implementa las buenas prácticas de la Sesión 14:
- Distinción Dato -> Hallazgo -> Insight (relevante, cuantificado, comparado, verificable).
- Prompt en 5 partes enviando solo agregados (sin códigos ni nombres de clientes).
- Salida estructurada en JSON + verificación automática de cifras contra la tabla real.
- Respaldo determinista con plantillas si no hay clave de API, falla la red o la IA inventa cifras.
"""

import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import requests
except ImportError:
    requests = None


def calcular_variacion_mensual(ventas_limpias, mes_objetivo="2024-06"):
    """Calcula la serie mensual de ventas netas, pedidos y variación porcentual mensual."""
    df = ventas_limpias.copy()
    df["mes_periodo"] = pd.to_datetime(df["fecha_factura"]).dt.to_period("M").astype(str)
    mensual = (
        df.groupby("mes_periodo", as_index=False)
        .agg(
            venta_neta=("venta_neta", "sum"),
            pedidos=("factura", "nunique"),
            transacciones=("factura", "count"),
            cajas=("unidades_cajas", "sum"),
        )
        .sort_values("mes_periodo")
        .reset_index(drop=True)
    )
    mensual["var_mes_pct"] = (mensual["venta_neta"].pct_change() * 100).round(2)
    promedio_sem = float(mensual["venta_neta"].mean())
    mensual["vs_promedio_pct"] = (((mensual["venta_neta"] / promedio_sem) - 1) * 100).round(2)
    mensual["venta_neta"] = mensual["venta_neta"].round(2)

    fila = mensual[mensual["mes_periodo"] == mes_objetivo]
    if fila.empty:
        raise ValueError(f"El mes '{mes_objetivo}' no existe en los datos limpios.")
    idx = fila.index[0]
    actual = mensual.loc[idx].to_dict()
    anterior = mensual.loc[idx - 1].to_dict() if idx > 0 else None

    return mensual, {
        "mes": mes_objetivo,
        "venta_neta": round(float(actual["venta_neta"]), 2),
        "pedidos": int(actual["pedidos"]),
        "var_mes_pct": None if pd.isna(actual["var_mes_pct"]) else float(actual["var_mes_pct"]),
        "vs_promedio_semestral_pct": float(actual["vs_promedio_pct"]),
        "promedio_semestral": round(promedio_sem, 2),
        "mes_anterior": anterior["mes_periodo"] if anterior else None,
        "venta_mes_anterior": round(float(anterior["venta_neta"]), 2) if anterior else None,
    }


def calcular_dias_atipicos(ventas_limpias, umbral_z=2.0):
    """Detecta días atípicos sobre el calendario completo (incluyendo días con venta 0)."""
    df = ventas_limpias.copy()
    df["fecha"] = pd.to_datetime(df["fecha_factura"]).dt.floor("D")
    diaria = df.groupby("fecha")["venta_neta"].sum()
    calendario = pd.date_range(diaria.index.min(), diaria.index.max(), freq="D")
    serie = diaria.reindex(calendario, fill_value=0.0)

    media = float(serie.mean())
    std = float(serie.std(ddof=0))
    z = (serie - media) / (std if std > 0 else 1.0)
    atipicos_df = pd.DataFrame(
        {"fecha": serie.index.strftime("%Y-%m-%d"), "venta_neta": serie.values.round(2), "z_score": z.values.round(2)}
    )
    atipicos = atipicos_df[atipicos_df["z_score"].abs() > umbral_z].sort_values("venta_neta", ascending=False)

    return {
        "total_dias_calendario": int(len(serie)),
        "dias_sin_venta": int((serie == 0).sum()),
        "media_diaria": round(media, 2),
        "desv_diaria": round(std, 2),
        "cantidad_dias_atipicos": int(len(atipicos)),
        "top_dias_atipicos": atipicos.head(5).to_dict(orient="records"),
    }


def calcular_impacto_devoluciones(ventas_limpias):
    """Cuantifica el impacto de Notas de Crédito / devoluciones frente a facturación bruta."""
    bruta = float(ventas_limpias.loc[ventas_limpias["venta_neta"] > 0, "venta_neta"].sum())
    nc = float(ventas_limpias.loc[ventas_limpias["venta_neta"] < 0, "venta_neta"].sum())
    neta = float(ventas_limpias["venta_neta"].sum())
    tasa_nc = abs(nc) / bruta * 100 if bruta > 0 else 0.0
    return {
        "venta_bruta": round(bruta, 2),
        "notas_credito_monto": round(nc, 2),
        "venta_neta_total": round(neta, 2),
        "tasa_devolucion_pct": round(tasa_nc, 2),
    }


def calcular_hallazgos(ventas_limpias, metricas_modelo=None, mes_objetivo="2024-06", umbral_z=2.0):
    """Consolida los hallazgos cuantificados y comparados del caso para gerencia."""
    mensual_df, resumen_mes = calcular_variacion_mensual(ventas_limpias, mes_objetivo=mes_objetivo)
    atipicos = calcular_dias_atipicos(ventas_limpias, umbral_z=umbral_z)
    devoluciones = calcular_impacto_devoluciones(ventas_limpias)

    lineas = (
        ventas_limpias.groupby("linea", as_index=False)
        .agg(venta_neta=("venta_neta", "sum"), transacciones=("factura", "count"))
        .sort_values("venta_neta", ascending=False)
        .reset_index(drop=True)
    )
    total_neto = float(lineas["venta_neta"].sum())
    lineas["participacion_pct"] = (lineas["venta_neta"] / total_neto * 100).round(2)
    lineas["venta_neta"] = lineas["venta_neta"].round(2)

    zonas = (
        ventas_limpias.groupby("region", as_index=False)
        .agg(venta_neta=("venta_neta", "sum"), transacciones=("factura", "count"))
        .sort_values("venta_neta", ascending=False)
        .reset_index(drop=True)
    )
    zonas["participacion_pct"] = (zonas["venta_neta"] / total_neto * 100).round(2)
    zonas["venta_neta"] = zonas["venta_neta"].round(2)

    concentracion_top2 = round(float(zonas.head(2)["participacion_pct"].sum()), 2)
    zona_negativa = zonas[zonas["venta_neta"] < 0].to_dict(orient="records")

    hallazgos = {
        "periodo_analizado": mes_objetivo,
        "venta_neta_semestral": round(total_neto, 2),
        "transacciones_comerciales": int(len(ventas_limpias)),
        "evolucion_mes": resumen_mes,
        "tabla_mensual": mensual_df.to_dict(orient="records"),
        "ranking_lineas": lineas.to_dict(orient="records"),
        "ranking_zonas": zonas.to_dict(orient="records"),
        "concentracion_top2_zonas_pct": concentracion_top2,
        "zonas_con_saldo_negativo": zona_negativa,
        "dias_atipicos": atipicos,
        "devoluciones": devoluciones,
        "modelo_recompra": metricas_modelo.get("modelo", {}) if metricas_modelo else {},
    }
    return hallazgos


def construir_prompt_insights(hallazgos):
    """Construye el prompt de 5 partes (Rol, Contexto, Datos agregados, Instrucciones, Formato JSON)."""
    datos_seguros = {
        "periodo_analizado": hallazgos["periodo_analizado"],
        "venta_neta_semestral": hallazgos["venta_neta_semestral"],
        "evolucion_mes": hallazgos["evolucion_mes"],
        "ranking_lineas": hallazgos["ranking_lineas"],
        "concentracion_top2_zonas_pct": hallazgos["concentracion_top2_zonas_pct"],
        "zonas_con_saldo_negativo": hallazgos["zonas_con_saldo_negativo"],
        "devoluciones": hallazgos["devoluciones"],
        "modelo_recompra": {
            "roc_auc_test": hallazgos.get("modelo_recompra", {}).get("roc_auc_test"),
            "recall_recompradores_test": hallazgos.get("modelo_recompra", {}).get("recall_recompradores_test"),
            "lift_top_20pct": hallazgos.get("modelo_recompra", {}).get("lift_top_20pct"),
            "captura_top_20pct": hallazgos.get("modelo_recompra", {}).get("captura_top_20pct"),
        },
    }
    return (
        "ROL: Analista comercial senior de Distribuidora de Bebidas Embotelladas (Panamá); redactas para gerencia.\n"
        "CONTEXTO: Cierre del primer semestre 2024 (Enero-Junio 2024), montos en dólares (USD/B/.).\n"
        f"DATOS (JSON agregado, sin datos personales): {json.dumps(datos_seguros, ensure_ascii=False)}\n"
        "INSTRUCCIONES: Redacta un resumen ejecutivo de 3 a 4 frases usando EXCLUSIVAMENTE las cifras presentes en el JSON, "
        "sin calcular ni redondear cifras nuevas y sin inventar causas externas.\n"
        'FORMATO: Devuelve solo un JSON válido con las claves "resumen", "cifras_usadas" (lista de números) y "recomendacion".'
    )


def extraer_cifras_permitidas(objeto):
    """Recopila recursivamente todos los números presentes en el diccionario de hallazgos."""
    permitidas = set()
    if isinstance(objeto, dict):
        for v in objeto.values():
            permitidas |= extraer_cifras_permitidas(v)
    elif isinstance(objeto, list):
        for v in objeto:
            permitidas |= extraer_cifras_permitidas(v)
    elif isinstance(objeto, (int, float)) and not isinstance(objeto, bool):
        val = float(objeto)
        permitidas.add(round(val, 2))
        permitidas.add(round(val, 1))
        permitidas.add(round(abs(val), 2))
        permitidas.add(round(abs(val), 1))
    return permitidas


def numeros_del_texto(texto):
    """Extrae números decimales o enteros mencionados en un texto."""
    limpio = texto.replace(",", "")
    coincidencias = re.findall(r"-?\d+(?:\.\d+)?", limpio)
    return [float(x) for x in coincidencias]


def leer_json_ia(texto):
    """Parsea la respuesta JSON del modelo validando sus claves obligatorias."""
    depurado = texto.strip()
    if depurado.startswith("```json"):
        depurado = depurado[len("```json"):].strip()
    if depurado.startswith("```"):
        depurado = depurado[3:].strip()
    if depurado.endswith("```"):
        depurado = depurado[:-3].strip()
    datos = json.loads(depurado)
    faltan = {"resumen", "cifras_usadas", "recomendacion"} - set(datos.keys())
    if faltan:
        raise ValueError(f"La respuesta de IA no incluye las claves obligatorias: {faltan}")
    return datos


def verificar_resumen_ia(respuesta_ia, hallazgos):
    """Comprueba que toda cifra citada en el resumen exista en los hallazgos calculados."""
    permitidas = extraer_cifras_permitidas(hallazgos)
    citadas = numeros_del_texto(respuesta_ia["resumen"])
    no_autorizadas = {
        c for c in citadas if round(c, 1) not in permitidas and round(c, 2) not in permitidas
    }
    return no_autorizadas


def redactar_plantilla_determinista(hallazgos):
    """Genera el resumen ejecutivo determinista a partir de las cifras verificadas."""
    ev = hallazgos["evolucion_mes"]
    top_linea = hallazgos["ranking_lineas"][0]
    mod = hallazgos.get("modelo_recompra", {})
    auc = mod.get("roc_auc_test", 0.0)
    lift20 = mod.get("lift_top_20pct", 0.0)
    captura20 = mod.get("captura_top_20pct", 0.0)

    var_txt = (
        f"una variación de {ev['var_mes_pct']}% frente a {ev['mes_anterior']}"
        if ev["var_mes_pct"] is not None
        else "sin mes previo de comparación"
    )
    resumen = (
        f"En {ev['mes']}, la venta neta comercial alcanzó {ev['venta_neta']:,.2f} USD ({var_txt} y "
        f"{ev['vs_promedio_semestral_pct']}% respecto al promedio semestral de {ev['promedio_semestral']:,.2f} USD). "
        f"En el acumulado del semestre ({hallazgos['venta_neta_semestral']:,.2f} USD), {top_linea['linea']} lideró con "
        f"{top_linea['participacion_pct']}% de participación y las dos primeras zonas concentraron el "
        f"{hallazgos['concentracion_top2_zonas_pct']}% del ingreso. "
        f"El modelo predictivo de recompra a 7 días obtuvo un ROC-AUC de {auc} en prueba y un Lift de {lift20}x en el top 20%."
    )
    recomendacion = (
        f"Priorizar la gestión de preventa sobre el 20% superior de clientes con mayor propensión de recompra "
        f"(captura {captura20}% de las recompras reales) y auditar las devoluciones en ZONA 05."
    )
    return {
        "origen": "plantilla_verificada",
        "resumen": resumen,
        "cifras_usadas": [
            ev["venta_neta"],
            ev["promedio_semestral"],
            hallazgos["venta_neta_semestral"],
            top_linea["participacion_pct"],
            hallazgos["concentracion_top2_zonas_pct"],
            auc,
            lift20,
            captura20,
        ],
        "recomendacion": recomendacion,
        "cifras_no_verificadas": [],
    }


def generar_narrativa_verificada(hallazgos, usar_ia=True, modelo_gemini="gemini-2.5-flash"):
    """Intenta redactar con IA (si hay clave y usar_ia=True) y verifica cifras; cae a plantilla si falla."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not usar_ia or not api_key or requests is None:
        return redactar_plantilla_determinista(hallazgos)

    prompt = construir_prompt_insights(hallazgos)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo_gemini}:generateContent"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    for intento in range(2):
        try:
            resp = requests.post(url, params={"key": api_key}, json=payload, timeout=20)
            resp.raise_for_status()
            texto = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = leer_json_ia(texto)
            no_verif = verificar_resumen_ia(parsed, hallazgos)
            if not no_verif:
                parsed["origen"] = f"ia_verificada ({modelo_gemini})"
                parsed["cifras_no_verificadas"] = []
                return parsed
        except Exception:
            continue

    respaldo = redactar_plantilla_determinista(hallazgos)
    respaldo["origen"] = "plantilla_verificada_respaldo"
    return respaldo


def generar_graficos_informe(hallazgos, carpeta_salida):
    """Genera y guarda los gráficos PNG del informe en salida/ usando plt.close()."""
    out = Path(carpeta_salida)
    out.mkdir(parents=True, exist_ok=True)
    rutas = {}

    # Gráfico 1: Evolución mensual de ventas netas
    df_mes = pd.DataFrame(hallazgos["tabla_mensual"])
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(df_mes["mes_periodo"], df_mes["venta_neta"] / 1e6, marker="o", linewidth=2.2, color="#D9531E")
    for _, row in df_mes.iterrows():
        ax.annotate(
            f"${row['venta_neta']/1e6:.2f}M",
            (row["mes_periodo"], row["venta_neta"] / 1e6),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
        )
    ax.set_title("Evolución Mensual de Venta Neta Comercial (Ene - Jun 2024)", fontweight="bold")
    ax.set_xlabel("Mes")
    ax.set_ylabel("Venta Neta (Millones USD)")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    p1 = out / "grafico_evolucion_mensual.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    rutas["evolucion_mensual"] = str(p1.name)

    # Gráfico 2: Participación por Línea y por Zona
    df_lin = pd.DataFrame(hallazgos["ranking_lineas"])
    df_zon = pd.DataFrame(hallazgos["ranking_zonas"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(df_lin["linea"], df_lin["venta_neta"] / 1e6, color=["#9E3B10", "#D9531E", "#F29D72"])
    axes[0].set_title("Venta Neta por Línea de Producto", fontweight="bold")
    axes[0].set_ylabel("Millones USD")
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].bar(df_zon["region"], df_zon["venta_neta"] / 1e6, color="#D9531E")
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set_title("Venta Neta por Región / Zona", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    p2 = out / "grafico_lineas_zonas.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    rutas["lineas_zonas"] = str(p2.name)

    # Gráfico 3: Curva de Lift por deciles (si existen métricas del modelo)
    tabla_deciles = hallazgos.get("modelo_recompra", {}).get("tabla_deciles", [])
    if tabla_deciles:
        df_dec = pd.DataFrame(tabla_deciles)
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        ax.bar(df_dec["decil"].astype(str), df_dec["lift"], color="#1F4E79")
        ax.axhline(1.0, color="#C0392B", linestyle="--", label="Línea Base Azar (1.0x)")
        ax.set_title("Lift Comercial por Decil de Propensión a Recompra (7 Días)", fontweight="bold")
        ax.set_xlabel("Decil de Propensión (1 = Mayor Probabilidad)")
        ax.set_ylabel("Lift (veces sobre el promedio)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        p3 = out / "grafico_deciles_lift.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        rutas["deciles_lift"] = str(p3.name)

    return rutas
