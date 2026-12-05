# -*- coding: utf-8 -*-
"""Script CLI de generación automática de hallazgos e informe gerencial.

Uso:
    python informe.py --mes 2024-06
    python informe.py --mes 2024-06 --sin-ia
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import markdown
import pandas as pd

from extraccion import cargar_ventas
from insights import (
    calcular_hallazgos,
    generar_graficos_informe,
    generar_narrativa_verificada,
)
from transformaciones import limpiar_ventas


def leer_argumentos():
    """Define y parsea los argumentos CLI de informe.py."""
    parser = argparse.ArgumentParser(description="Genera el informe gerencial automático del caso.")
    parser.add_argument("--config", default="config.json", help="Ruta al archivo config.json")
    parser.add_argument("--mes", default="2024-06", help="Mes objetivo en formato AAAA-MM")
    parser.add_argument("--sin-ia", action="store_true", help="Fuerza redacción determinista por plantillas")
    parser.add_argument(
        "--nivel-log",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING"],
        help="Nivel de registro en consola y archivo",
    )
    return parser.parse_args()


def configurar_log(carpeta_salida, nombre="informe", nivel="INFO"):
    """Configura logging en consola y archivo UTF-8."""
    carpeta = Path(carpeta_salida)
    carpeta.mkdir(parents=True, exist_ok=True)
    nivel_num = getattr(logging, nivel.upper(), logging.INFO)
    logging.basicConfig(
        level=nivel_num,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(carpeta / f"{nombre}.log", mode="w", encoding="utf-8"),
        ],
        force=True,
    )
    return logging.getLogger(nombre)


def construir_markdown_informe(hallazgos, narrativa, graficos):
    """Construye el reporte Markdown completo con tablas verificadas y fuente citada."""
    ev = hallazgos["evolucion_mes"]
    df_mes = pd.DataFrame(hallazgos["tabla_mensual"])
    df_lin = pd.DataFrame(hallazgos["ranking_lineas"])
    df_zon = pd.DataFrame(hallazgos["ranking_zonas"])
    dev = hallazgos["devoluciones"]
    ati = hallazgos["dias_atipicos"]
    mod = hallazgos.get("modelo_recompra", {})

    lineas_md = [
        f"# Informe Comercial y Predictivo — Periodo {hallazgos['periodo_analizado']}",
        "",
        f"*Generado automáticamente ({narrativa['origen']}) · Distribuidora de Bebidas Embotelladas (Panamá)*",
        "",
        "## 1. Resumen Ejecutivo",
        narrativa["resumen"],
        "",
        f"**Recomendación accionable:** {narrativa['recomendacion']}",
        "",
        "## 2. Hallazgos Clave Cuantificados",
        f"- **Desempeño del mes ({ev['mes']}):** Venta neta de **${ev['venta_neta']:,.2f}** ({ev['pedidos']:,} pedidos), "
        f"con variación de **{ev['var_mes_pct']}%** vs. {ev['mes_anterior']} y **{ev['vs_promedio_semestral_pct']}%** vs. promedio semestral.",
        f"- **Liderazgo por categoría:** `{df_lin.iloc[0]['linea']}` aporta **${df_lin.iloc[0]['venta_neta']:,.2f}** "
        f"(**{df_lin.iloc[0]['participacion_pct']}%** del total).",
        f"- **Concentración territorial:** Top 2 zonas (`{df_zon.iloc[0]['region']}` y `{df_zon.iloc[1]['region']}`) "
        f"concentran **{hallazgos['concentracion_top2_zonas_pct']}%** de las ventas; `ZONA 05` cierra con saldo neto negativo por devoluciones.",
        f"- **Tasa de devolución / Notas de Crédito:** **${abs(dev['notas_credito_monto']):,.2f}** (**{dev['tasa_devolucion_pct']}%** sobre la venta bruta).",
        f"- **Días atípicos (calendario completo de {ati['total_dias_calendario']} días):** **{ati['cantidad_dias_atipicos']}** días superan |z| > 2.0 "
        f"(incluyendo {ati['dias_sin_venta']} días sin facturación).",
        "",
    ]

    df_mes_fmt = df_mes.copy()
    df_mes_fmt["venta_neta"] = df_mes_fmt["venta_neta"].map(lambda x: f"${x:,.2f}")
    df_mes_fmt["pedidos"] = df_mes_fmt["pedidos"].map(lambda x: f"{int(x):,}")
    df_mes_fmt["transacciones"] = df_mes_fmt["transacciones"].map(lambda x: f"{int(x):,}")
    df_mes_fmt["cajas"] = df_mes_fmt["cajas"].map(lambda x: f"{int(x):,}")
    df_mes_fmt["var_mes_pct"] = df_mes_fmt["var_mes_pct"].map(lambda x: "-" if pd.isna(x) else f"{x:+.2f}%")
    df_mes_fmt["vs_promedio_pct"] = df_mes_fmt["vs_promedio_pct"].map(lambda x: f"{x:+.2f}%")

    df_lin_fmt = df_lin.copy()
    df_lin_fmt["venta_neta"] = df_lin_fmt["venta_neta"].map(lambda x: f"${x:,.2f}")
    df_lin_fmt["transacciones"] = df_lin_fmt["transacciones"].map(lambda x: f"{int(x):,}")
    df_lin_fmt["participacion_pct"] = df_lin_fmt["participacion_pct"].map(lambda x: f"{x:.2f}%")

    df_zon_fmt = df_zon.copy()
    df_zon_fmt["venta_neta"] = df_zon_fmt["venta_neta"].map(lambda x: f"${x:,.2f}")
    df_zon_fmt["transacciones"] = df_zon_fmt["transacciones"].map(lambda x: f"{int(x):,}")
    df_zon_fmt["participacion_pct"] = df_zon_fmt["participacion_pct"].map(lambda x: f"{x:.2f}%")

    lineas_md += [
        "## 3. Evolución Mensual y Desglose por Línea / Zona",
        df_mes_fmt.to_markdown(index=False),
        "",
        df_lin_fmt.to_markdown(index=False),
        "",
        df_zon_fmt.to_markdown(index=False),
        "",
    ]

    if mod:
        lineas_md += [
            "## 4. Desempeño del Modelo Predictivo de Recompra (H = 7 días)",
            f"- **ROC-AUC Validación Cruzada (5-Fold):** `{mod.get('roc_auc_cv_mean')}` ± `{mod.get('roc_auc_cv_std')}` (Línea Base: `{mod.get('roc_auc_linea_base')}`)",
            f"- **ROC-AUC en Prueba (`X_test`):** **`{mod.get('roc_auc_test')}`**",
            f"- **Recall de Recompradores (Clase 1):** **`{round(mod.get('recall_recompradores_test', 0) * 100, 2)}%`**",
            f"- **Lift Top 10% / Top 20%:** **`{mod.get('lift_top_10pct')}x`** / **`{mod.get('lift_top_20pct')}x`** "
            f"(captura **{mod.get('captura_top_20pct')}%** de las recompras)",
            "",
        ]

    lineas_md += [
        "## 5. Gráficos Generados",
        f"![Evolución Mensual]({graficos.get('evolucion_mensual', '')})",
        f"![Líneas y Zonas]({graficos.get('lineas_zonas', '')})",
    ]
    if "deciles_lift" in graficos:
        lineas_md.append(f"![Deciles Lift]({graficos['deciles_lift']})")

    lineas_md += [
        "",
        "---",
        "*Fuente: Base transaccional `datos/bbdd_ventas.csv` (Ene–Jun 2024) e instantáneas locales en `datos_api/` y `datos_web/`.*",
    ]
    return "\n".join(lineas_md)


def ejecutar_informe(cfg, base_dir, log, mes="2024-06", sin_ia=False):
    """Ejecuta el flujo completo de generación de hallazgos, gráficos e informe."""
    if not re.match(r"^\d{4}-(0[1-9]|1[0-2])$", mes):
        raise ValueError(f"Formato inválido para --mes ('{mes}'). Use AAAA-MM.")

    rutas = cfg["rutas"]
    carpeta_salida = base_dir / rutas["carpeta_salida"]
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    log.info("1/4 Cargando y limpiando transacciones desde %s", base_dir / rutas["datos_ventas"])
    df_crudo = cargar_ventas(base_dir / rutas["datos_ventas"])
    ventas_limpias, _ = limpiar_ventas(df_crudo, excluir_no_comerciales=True)

    ruta_metricas = base_dir / rutas["ruta_metricas"]
    metricas_modelo = json.loads(ruta_metricas.read_text(encoding="utf-8")) if ruta_metricas.exists() else None

    log.info("2/4 Calculando hallazgos comparados para el mes %s...", mes)
    hallazgos = calcular_hallazgos(
        ventas_limpias,
        metricas_modelo=metricas_modelo,
        mes_objetivo=mes,
        umbral_z=cfg["parametros_insights"]["umbral_z_atipico"],
    )

    log.info("3/4 Generando narrativa verificada (usar_ia=%s)...", not sin_ia)
    narrativa = generar_narrativa_verificada(
        hallazgos,
        usar_ia=not sin_ia,
        modelo_gemini=cfg["parametros_insights"]["proveedor_ia"],
    )
    ruta_ia = carpeta_salida / f"respuesta_ia_{mes}.json"
    ruta_ia.write_text(json.dumps(narrativa, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info("4/4 Exportando gráficos PNG, Markdown y HTML en %s...", carpeta_salida)
    graficos = generar_graficos_informe(hallazgos, carpeta_salida)
    md_texto = construir_markdown_informe(hallazgos, narrativa, graficos)

    ruta_md = carpeta_salida / f"informe_{mes}.md"
    ruta_md.write_text(md_texto, encoding="utf-8")

    html_cuerpo = markdown.markdown(md_texto, extensions=["tables"])
    html_completo = (
        "<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>"
        f"<title>Informe {mes}</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;line-height:1.5;}"
        "table{border-collapse:collapse;width:100%;margin:1rem 0;}th,td{border:1px solid #ddd;padding:6px 10px;text-align:left;}"
        "th{background:#f4f4f4;}img{max-width:100%;height:auto;}</style></head><body>"
        f"{html_cuerpo}</body></html>"
    )
    ruta_html = carpeta_salida / f"informe_{mes}.html"
    ruta_html.write_text(html_completo, encoding="utf-8")

    log.info("Informe generado exitosamente: %s y %s", ruta_md.name, ruta_html.name)
    return ruta_md, ruta_html


def main():
    args = leer_argumentos()
    ruta_cfg = Path(args.config)
    if not ruta_cfg.exists():
        print(f"ERROR: No existe el archivo de configuración: {ruta_cfg}", file=sys.stderr)
        sys.exit(1)
    cfg = json.loads(ruta_cfg.read_text(encoding="utf-8"))
    base_dir = ruta_cfg.resolve().parent
    log = configurar_log(base_dir / cfg["rutas"]["carpeta_salida"], nombre="informe", nivel=args.nivel_log)
    try:
        ejecutar_informe(cfg, base_dir, log, mes=args.mes, sin_ia=args.sin_ia)
    except Exception:
        log.exception("El proceso de informe se detuvo por un error.")
        sys.exit(1)


if __name__ == "__main__":
    main()
