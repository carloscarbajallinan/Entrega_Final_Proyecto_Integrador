# -*- coding: utf-8 -*-
"""Suite de pruebas automatizadas (pytest) para el Proyecto Integrador Final."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from atributos import MedianaPorGrupo, atributos_contexto_cliente, atributos_ratio_consumo
from insights import calcular_dias_atipicos, leer_json_ia, verificar_resumen_ia
from transformaciones import construir_cohorte_recompra_cliente, limpiar_ventas


ROOT = Path(__file__).resolve().parent.parent


def _df_ventas_sintetico():
    """Genera un mini DataFrame con los casos de borde del negocio."""
    return pd.DataFrame(
        {
            "factura": ["F1", "F1", "F2", "F3", "F4", "F5"],
            "codigo_producto": ["P1", "P1", "P2", "P3", "P4", "P5"],
            "descripcion_producto": [
                "SOLARIS LATA 350",
                "SOLARIS LATA 350",
                "CRISTALUZ PET 1L",
                "AQUAVIT 500ML",
                "SOLARIS LATA 350",
                "AQUAVIT 500ML",
            ],
            "marca": ["CRISTALUZ", "SOLARIS", "CRISTALUZ", "AQUAVIT", "SOLARIS", "AQUAVIT"],
            "clase_documento": ["FACTURA", "FACTURA", "NC", "FACTURA", "FACTURA", "FACTURA"],
            "fecha_factura": [
                "2024-04-01",
                "2024-04-01",
                "2024-04-05",
                "2024-04-10",
                "2024-04-18",
                "2024-04-12",
            ],
            "region": ["ZONA 01", "ZONA 01", "ZONA 03", "ZONA 01", "ZONA 01", "ZONA 02"],
            "linea": ["CERVEZAS", "CERVEZAS", "CERVEZAS", "AGUA EMBOTELLADA", "CERVEZAS", "AGUA EMBOTELLADA"],
            "segmento_canal": ["TIENDA", "TIENDA", None, "BODEGA", "BODEGA", "CONTROL INTERNO"],
            "tipo_negocio": ["MINIMARKET", "MINIMARKET", None, "BODEGA", "BODEGA", "INTERNO"],
            "nombre_cliente": ["A", "A", "B", "C", "C", "INTERNO"],
            "nombre_negocio": ["N1", "N1", "N2", "N3", "N3", "INTERNO"],
            "codigo_cliente": ["C1", "C1", "C2", "C3", "C3", "C99"],
            "unidades_cajas": [5.0, 5.0, 2.0, 10.0, 4.0, 100.0],
            "botellas_por_caja": [12.0, 12.0, 12.0, 24.0, 12.0, 12.0],
            "unidades_botellas": [60.0, 60.0, 24.0, 240.0, 48.0, 1200.0],
            "precio_u": [10.0, 10.0, 12.0, 8.0, 10.0, 1.0],
            "precio_total": [0.0, 50.0, -24.0, 80.0, 40.0, 100.0],
            "venta_neta": [0.0, 50.0, -24.0, 80.0, 40.0, 100.0],
            "descuento": [np.nan, 0.0, 0.0, 5.0, 0.0, 0.0],
            "obsequio": [None, None, None, "X", None, None],
            "bonificacion": [None, None, None, None, None, None],
            "descuento_factura": [None, None, None, None, None, None],
        }
    )


def test_limpiar_ventas_reglas_y_no_mutacion():
    crudo = _df_ventas_sintetico()
    copia_original = crudo.copy()
    limpio, resumen = limpiar_ventas(crudo, excluir_no_comerciales=True)

    # No muta el DataFrame de entrada
    pd.testing.assert_frame_equal(crudo, copia_original)
    # Elimina 1 duplicado fantasma en cero y 1 fila CONTROL INTERNO
    assert len(limpio) == 4
    assert resumen["duplicados_fantasma_eliminados"] == 1
    assert resumen["canales_no_comerciales_excluidos"] == 1
    assert "NC" not in set(limpio["clase_documento"])
    assert set(limpio["clase_documento"]) <= {"FACTURA", "NOTA CREDITO"}
    assert (limpio.groupby("codigo_producto")["marca"].nunique() <= 1).all()


def test_cohorte_sin_fuga_temporal():
    crudo = _df_ventas_sintetico()
    limpio, _ = limpiar_ventas(crudo, excluir_no_comerciales=True)
    cohorte = construir_cohorte_recompra_cliente(
        limpio, t_corte="2024-04-15", ventana_dias=7, dias_actividad_previa=45
    )
    # Cliente C3 compró el 2024-04-10 (histórico) y el 2024-04-18 (ventana futura) -> target=1
    c3 = cohorte[cohorte["codigo_cliente"] == "C3"].iloc[0]
    assert c3["recompra_target"] == 1
    assert c3["venta_total"] == pytest.approx(80.0)  # No incluye la compra futura de 40.0
    assert (cohorte["recencia_dias"] >= 0).all()


def test_atributos_y_mediana_por_grupo_sin_fuga():
    train = pd.DataFrame(
        {
            "tipo_negocio": ["BODEGA", "BODEGA", "BAR", "BAR"],
            "ticket_promedio": [100.0, 200.0, 300.0, 500.0],
            "antiguedad_dias": [0, 70, 30, 90],
            "n_pedidos": [1, 5, 2, 4],
            "recencia_dias": [5, 25, 10, 30],
            "cajas_totales": [0, 20, 10, 40],
            "venta_total": [100.0, 400.0, 300.0, 800.0],
        }
    )
    test = pd.DataFrame(
        {
            "tipo_negocio": ["NUEVO_TIPO", "BODEGA"],
            "ticket_promedio": [250.0, 150.0],
        }
    )

    ctx = atributos_contexto_cliente(train)
    assert list(ctx["es_cliente_antiguo"]) == [0, 1, 0, 1]
    assert list(ctx["compra_frecuente"]) == [0, 1, 0, 1]
    assert list(ctx["en_riesgo_inactividad"]) == [0, 1, 0, 1]

    rat = atributos_ratio_consumo(train)
    assert not rat["cajas_por_dia_activo"].isna().any()
    assert not rat["ticket_por_caja"].isna().any()

    mpg = MedianaPorGrupo(grupo="tipo_negocio", columna="ticket_promedio").fit(train)
    out = mpg.transform(test)
    # NUEVO_TIPO usa la mediana global de train (250.0) -> ratio = 1.0
    assert out.loc[0, "ticket_promedio_rel"] == pytest.approx(1.0)
    # BODEGA usa mediana de BODEGA en train (150.0) -> ratio = 1.0
    assert out.loc[1, "ticket_promedio_rel"] == pytest.approx(1.0)


def test_insights_calendario_completo_y_verificacion_ia():
    df = pd.DataFrame(
        {
            "fecha_factura": ["2024-01-01", "2024-01-10"],
            "venta_neta": [100.0, 500.0],
        }
    )
    res = calcular_dias_atipicos(df, umbral_z=2.0)
    assert res["total_dias_calendario"] == 10
    assert res["dias_sin_venta"] == 8

    hallazgos = {"evolucion_mes": {"venta_neta": 108993179.06}, "ranking_lineas": [{"participacion_pct": 65.88}]}
    ia_ok = leer_json_ia('{"resumen": "Venta de 108993179.06 con 65.88%.", "cifras_usadas": [108993179.06, 65.88], "recomendacion": "Mantener"}')
    assert verificar_resumen_ia(ia_ok, hallazgos) == set()

    ia_alucinada = {"resumen": "Venta crecerá a 999999.0 en julio.", "cifras_usadas": [999999.0], "recomendacion": "Subir"}
    no_verif = verificar_resumen_ia(ia_alucinada, hallazgos)
    assert 999999.0 in no_verif


def test_pipeline_serializado_predice_clientes_crudos():
    ruta_modelo = ROOT / "modelos" / "pipeline_recompra_clientes.joblib"
    ruta_cfg = ROOT / "config.json"
    if not ruta_modelo.exists():
        pytest.skip("Ejecute primero preparar.py para generar el modelo serializado.")

    modelo = joblib.load(ruta_modelo)
    cfg = json.loads(ruta_cfg.read_text(encoding="utf-8"))
    muestra = pd.DataFrame(
        [
            {
                "region": "ZONA 03",
                "tipo_negocio": "MINIMARKET",
                "segmento_canal": "TRADICIONAL",
                "recencia_dias": 4,
                "antiguedad_dias": 85,
                "n_pedidos": 8,
                "cajas_totales": 45,
                "venta_total": 1850.0,
                "ticket_promedio": 231.25,
                "cajas_por_pedido": 5.62,
                "pct_cerveza": 0.72,
                "frecuencia_semanal": 0.61,
                "densidad_hab_km2": 1200.0,
                "pct_compras_lluvia": 0.25,
                "compras_en_feriado": 1,
            }
        ]
    )
    probs = modelo.predict_proba(muestra)[:, 1]
    assert len(probs) == 1
    assert 0.0 <= float(probs[0]) <= 1.0
    assert cfg["metrica_optimizacion"] == "roc_auc"
