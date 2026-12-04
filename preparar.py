# -*- coding: utf-8 -*-
"""Script CLI reproducible de preparación de datos, integración y modelado.

Uso:
    python preparar.py --config config.json
    python preparar.py --config config.json --mes 2024-04 --nivel-log INFO
"""

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

from atributos import MedianaPorGrupo, atributos_contexto_cliente, atributos_ratio_consumo
from extraccion import (
    cargar_ventas,
    integrar_todas_las_fuentes,
    obtener_clima_api,
    scrapear_demografia_web,
    scrapear_feriados_web,
    scrapear_indicadores_web,
)
from transformaciones import (
    calcular_indicadores_linea,
    calcular_indicadores_zona,
    construir_cohorte_recompra_cliente,
    limpiar_ventas,
)


def leer_argumentos():
    """Lee y define los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Prepara datos, integra fuentes externas y entrena el pipeline de recompra."
    )
    parser.add_argument("--config", default="config.json", help="Ruta al archivo config.json")
    parser.add_argument("--mes", default=None, help="Mes de referencia opcional en formato AAAA-MM")
    parser.add_argument(
        "--actualizar",
        action="store_true",
        help="Intenta actualizar fuentes externas antes de usar instantáneas locales",
    )
    parser.add_argument(
        "--nivel-log",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING"],
        help="Nivel de detalle del registro",
    )
    return parser.parse_args()


def configurar_log(carpeta_salida, nombre="preparar", nivel="INFO"):
    """Configura logging hacia consola y archivo UTF-8 en salida/."""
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


def leer_config(ruta_config):
    """Carga y valida el archivo JSON de configuración."""
    ruta = Path(ruta_config)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {ruta}")
    return json.loads(ruta.read_text(encoding="utf-8"))


def armar_columnas(categoricas, numericas):
    """Construye el ColumnTransformer con imputación, codificación y escalado."""
    return ColumnTransformer(
        [
            (
                "cat",
                Pipeline(
                    [
                        ("imputar", SimpleImputer(strategy="most_frequent")),
                        (
                            "codificar",
                            OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
                        ),
                    ]
                ),
                categoricas,
            ),
            (
                "num",
                Pipeline(
                    [
                        ("imputar", SimpleImputer(strategy="median")),
                        ("escalar", StandardScaler()),
                    ]
                ),
                numericas,
            ),
        ],
        remainder="drop",
    )


def construir_pipeline_modelo(cfg):
    """Arma el Pipeline completo (preparación + regresión logística balanceada)."""
    vars_cfg = cfg["definicion_variables"]
    categoricas = vars_cfg["categoricas"]
    numericas_todo = (
        vars_cfg["numericas_rfm"]
        + vars_cfg["numericas_externas"]
        + vars_cfg["numericas_contexto"]
        + vars_cfg["numericas_con_estado"]
    )
    semilla = cfg["parametros_particion"]["semilla"]

    preparacion = Pipeline(
        [
            ("contexto", FunctionTransformer(atributos_contexto_cliente)),
            ("ratios", FunctionTransformer(atributos_ratio_consumo)),
            ("rel_ticket", MedianaPorGrupo(grupo="tipo_negocio", columna="ticket_promedio")),
            ("columnas", armar_columnas(categoricas, numericas_todo)),
        ]
    )
    preparacion.named_steps["columnas"].set_output(transform="pandas")

    return Pipeline(
        [
            ("preparacion", preparacion),
            ("modelo", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=semilla)),
        ]
    )


def calcular_tabla_lift(y_real, prob_pred):
    """Calcula la tabla de deciles y Lift comercial sobre X_test."""
    df_lift = pd.DataFrame({"y_real": np.asarray(y_real), "prob": np.asarray(prob_pred)})
    df_lift["decil"] = 10 - pd.qcut(df_lift["prob"], q=10, labels=False, duplicates="drop")
    resumen = (
        df_lift.groupby("decil", as_index=False)
        .agg(clientes=("y_real", "count"), recompradores=("y_real", "sum"), tasa_recompra=("y_real", "mean"))
        .sort_values("decil")
    )
    resumen["recompradores_acum"] = resumen["recompradores"].cumsum()
    total_pos = max(int(df_lift["y_real"].sum()), 1)
    tasa_base = max(float(df_lift["y_real"].mean()), 1e-9)
    resumen["pct_recompradores_capturados"] = (resumen["recompradores_acum"] / total_pos * 100).round(2)
    resumen["lift"] = (resumen["tasa_recompra"] / tasa_base).round(2)
    return resumen


def ejecutar(cfg, base_dir, log, mes=None, actualizar=False):
    """Ejecuta de principio a fin la preparación, integración y modelado."""
    if mes is not None and not re.match(r"^\d{4}-(0[1-9]|1[0-2])$", mes):
        raise ValueError(f"Formato inválido para --mes ('{mes}'). Use AAAA-MM, por ejemplo 2024-04.")

    rutas = cfg["rutas"]
    controles = cfg["controles_calidad"]
    t_inicio = time.perf_counter()

    # 1. Carga y limpieza reproducible
    ruta_ventas = base_dir / rutas["datos_ventas"]
    log.info("1/5 Cargando ventas crudas desde %s", ruta_ventas)
    df_crudo = cargar_ventas(ruta_ventas)
    ventas_limpias, resumen_limpieza = limpiar_ventas(df_crudo, excluir_no_comerciales=True)

    assert len(ventas_limpias) == controles["filas_limpias_comerciales"], (
        f"Se esperaban {controles['filas_limpias_comerciales']} filas limpias, se obtuvieron {len(ventas_limpias)}"
    )
    venta_total = round(float(ventas_limpias["venta_neta"].sum()), 2)
    assert abs(venta_total - controles["venta_neta_comercial_control"]) < 1.0, (
        f"Diferencia en control de venta neta: {venta_total} vs {controles['venta_neta_comercial_control']}"
    )
    log.info(
        "Limpieza validada: %d filas comerciales | Venta neta: $%s",
        len(ventas_limpias),
        f"{venta_total:,.2f}",
    )

    if mes is not None:
        n_mes = int((ventas_limpias["fecha_factura"].dt.to_period("M").astype(str) == mes).sum())
        if n_mes == 0:
            raise ValueError(f"No existen transacciones comerciales para el mes {mes}.")
        log.info("Verificación de mes %s: %d transacciones comerciales disponibles.", mes, n_mes)

    # 2. Integración de fuentes externas
    log.info("2/5 Integrando 4 fuentes externas (actualizar=%s)", actualizar)
    df_clima = obtener_clima_api(
        base_dir / rutas["instantanea_clima_csv"], base_dir / rutas["instantanea_clima_json"]
    )
    df_feriados = scrapear_feriados_web(
        base_dir / rutas["instantanea_feriados_html"], base_dir / rutas["instantanea_feriados_csv"]
    )
    df_demografia = scrapear_demografia_web(
        base_dir / rutas["instantanea_demografia_html"], base_dir / rutas["instantanea_demografia_csv"]
    )
    df_indicadores = scrapear_indicadores_web(
        base_dir / rutas["instantanea_indicadores_html"], base_dir / rutas["instantanea_indicadores_csv"]
    )
    ventas_integradas = integrar_todas_las_fuentes(
        ventas_limpias,
        df_clima,
        df_feriados,
        df_demografia,
        df_indicadores,
        total_control=controles["venta_neta_comercial_control"],
    )
    log.info("Integración completada: shape=%s", ventas_integradas.shape)

    # 3. Construcción de cohorte anti-fuga
    p_cohorte = cfg["parametros_cohorte"]
    log.info("3/5 Construyendo cohorte B2B al corte %s (H=%d días)", p_cohorte["fecha_corte"], p_cohorte["ventana_dias"])
    cohorte = construir_cohorte_recompra_cliente(
        ventas_integradas,
        t_corte=p_cohorte["fecha_corte"],
        ventana_dias=p_cohorte["ventana_dias"],
        dias_actividad_previa=p_cohorte["dias_actividad_previa"],
    )
    ruta_cohorte = base_dir / rutas["ruta_cohorte"]
    ruta_cohorte.parent.mkdir(parents=True, exist_ok=True)
    cohorte.to_csv(ruta_cohorte, index=False)
    log.info(
        "Cohorte guardada en %s (%d clientes activos, tasa recompra=%.2f%%)",
        ruta_cohorte,
        len(cohorte),
        cohorte["recompra_target"].mean() * 100,
    )

    # 4. Entrenamiento, validación cruzada y GridSearchCV
    p_part = cfg["parametros_particion"]
    semilla = p_part["semilla"]
    _, muestra = train_test_split(
        cohorte,
        test_size=p_part["tamano_muestra_modelado"],
        stratify=cohorte["recompra_target"],
        random_state=semilla,
    )
    muestra = muestra.reset_index(drop=True)
    y = muestra[cfg["definicion_variables"]["objetivo"]]
    cols_excluir = cfg["definicion_variables"]["descartadas_por_fuga"] + [
        "codigo_cliente",
        cfg["definicion_variables"]["objetivo"],
    ]
    X = muestra.drop(columns=[c for c in cols_excluir if c in muestra.columns])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=p_part["test_size"], stratify=y, random_state=semilla
    )

    modelo_completo = construir_pipeline_modelo(cfg)
    cv = StratifiedKFold(n_splits=p_part["pliegues_cv"], shuffle=True, random_state=semilla)

    log.info("4/5 Ejecutando validación cruzada (%d folds, scoring=roc_auc) y GridSearchCV...", p_part["pliegues_cv"])
    puntajes_cv = cross_val_score(modelo_completo, X_train, y_train, cv=cv, scoring="roc_auc")
    dummy = DummyClassifier(strategy="most_frequent")
    puntaje_dummy = float(cross_val_score(dummy, X_train, y_train, cv=cv, scoring="roc_auc").mean())

    grilla = {
        "preparacion__columnas__num__escalar": [StandardScaler(), RobustScaler(), "passthrough"],
        "preparacion__rel_ticket__grupo": ["tipo_negocio", "region"],
    }
    busqueda = GridSearchCV(modelo_completo, grilla, cv=cv, scoring="roc_auc")
    busqueda.fit(X_train, y_train)
    final = busqueda.best_estimator_

    # Examen final único en X_test
    prob_test = final.predict_proba(X_test)[:, 1]
    pred_test = final.predict(X_test)
    auc_test = float(roc_auc_score(y_test, prob_test))
    cm = confusion_matrix(y_test, pred_test)
    recall_c1 = float(cm[1, 1] / (cm[1, 0] + cm[1, 1]))
    tabla_lift = calcular_tabla_lift(y_test, prob_test)
    lift_top10 = float(tabla_lift.loc[tabla_lift["decil"] == 1, "lift"].iloc[0])
    lift_top20 = float(tabla_lift.loc[tabla_lift["decil"] <= 2, "recompradores"].sum() / (len(y_test) * 0.20) / y_test.mean())
    captura_top20 = float(tabla_lift.loc[tabla_lift["decil"] == 2, "pct_recompradores_capturados"].iloc[0])

    # Sensibilidad multi-horizonte
    sensibilidad = []
    for h in p_cohorte["horizontes_sensibilidad"]:
        coh_h = construir_cohorte_recompra_cliente(
            ventas_integradas,
            t_corte=p_cohorte["fecha_corte"],
            ventana_dias=h,
            dias_actividad_previa=p_cohorte["dias_actividad_previa"],
        )
        sensibilidad.append(
            {
                "horizonte_dias": h,
                "clientes_activos": int(len(coh_h)),
                "recompradores": int(coh_h["recompra_target"].sum()),
                "tasa_recompra_pct": round(float(coh_h["recompra_target"].mean() * 100), 2),
            }
        )

    # 5. Serialización y métricas
    log.info("5/5 Serializando pipeline y guardando métricas...")
    ruta_mod = base_dir / rutas["ruta_pipeline_final"]
    ruta_mod.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, ruta_mod)

    versiones = {
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "numpy": np.__version__,
        "roc_auc_cv_mean": round(float(puntajes_cv.mean()), 4),
        "roc_auc_cv_std": round(float(puntajes_cv.std()), 4),
        "roc_auc_prueba": round(auc_test, 4),
        "roc_auc_linea_base": round(puntaje_dummy, 4),
        "recall_recompradores": round(recall_c1, 4),
        "lift_top_10pct": round(lift_top10, 2),
        "lift_top_20pct": round(lift_top20, 2),
        "captura_top_20pct": round(captura_top20, 2),
    }
    (base_dir / rutas["ruta_versiones"]).write_text(json.dumps(versiones, indent=2), encoding="utf-8")

    metricas_detalle = {
        "resumen_limpieza": resumen_limpieza,
        "indicadores_linea": calcular_indicadores_linea(ventas_limpias).to_dict(orient="records"),
        "indicadores_zona": calcular_indicadores_zona(ventas_limpias).to_dict(orient="records"),
        "modelo": {
            "mejores_parametros": {k: str(v) for k, v in busqueda.best_params_.items()},
            "roc_auc_cv_mean": versiones["roc_auc_cv_mean"],
            "roc_auc_cv_std": versiones["roc_auc_cv_std"],
            "roc_auc_linea_base": versiones["roc_auc_linea_base"],
            "roc_auc_test": versiones["roc_auc_prueba"],
            "recall_recompradores_test": versiones["recall_recompradores"],
            "matriz_confusion_test": cm.tolist(),
            "lift_top_10pct": versiones["lift_top_10pct"],
            "lift_top_20pct": versiones["lift_top_20pct"],
            "captura_top_20pct": versiones["captura_top_20pct"],
            "tabla_deciles": tabla_lift.to_dict(orient="records"),
        },
        "sensibilidad_horizontes": sensibilidad,
        "tiempo_total_seg": round(time.perf_counter() - t_inicio, 2),
    }
    (base_dir / rutas["ruta_metricas"]).write_text(
        json.dumps(metricas_detalle, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (base_dir / rutas["ruta_resumen_limpieza"]).write_text(
        json.dumps(resumen_limpieza, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    log.info(
        "Proceso completado en %.2f s | ROC-AUC Test=%.4f | Recall=%.2f%% | Lift Top20=%.2fx",
        metricas_detalle["tiempo_total_seg"],
        auc_test,
        recall_c1 * 100,
        lift_top20,
    )
    return metricas_detalle


def main():
    args = leer_argumentos()
    base_dir = Path(args.config).resolve().parent
    cfg = leer_config(args.config)
    log = configurar_log(base_dir / cfg["rutas"]["carpeta_salida"], nombre="preparar", nivel=args.nivel_log)
    try:
        ejecutar(cfg, base_dir, log, mes=args.mes, actualizar=args.actualizar)
    except Exception:
        log.exception("El proceso de preparación se detuvo por un error.")
        sys.exit(1)


if __name__ == "__main__":
    main()
