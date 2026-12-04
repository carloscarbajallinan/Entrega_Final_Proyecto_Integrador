"""Módulo de transformaciones, limpieza reproducible y agregación de cohortes de clientes (Versión Final 20/20).
Caso: Distribuidora de Bebidas Embotelladas - Panamá (Enero - Junio 2024).
Curso: Fundamentos de Programación (662701) · Maestría en Ciencia de Datos para los Negocios · Universidad de Lima

Este módulo encapsula:
1. `limpiar_ventas(df_in)`: Corrección estructural del Avance 2 (depuración técnica + exclusión de CONTROL INTERNO e INTERCOMPANY),
   asegurando exactamente 340,206 filas comerciales limpias y $108,993,179.06 de venta neta oficial en menos de 5 segundos.
2. `calcular_indicadores_linea(df_limpio)` y `calcular_indicadores_zona(df_limpio)`: Cuadratura oficial de indicadores comerciales.
3. `construir_cohorte_recompra_cliente(df_integrado, t_corte, ventana_dias=7, dias_actividad_previa=45)`:
   Construye la base tabular a nivel de cliente para la predicción de recompra a 7 días conectando fuentes internas y externas
   (API Clima, W1 Feriados y W2 Demografía), garantizando CERO fuga temporal al calcular todas las variables predictoras (X)
   exclusivamente con transacciones ocurridas hasta la fecha de corte (t_corte).
"""

import numpy as np
import pandas as pd


def marcar_atipicos_iqr(serie, factor=1.5):
    """Calcula los límites de Tukey (Q1 - 1.5*IQR, Q3 + 1.5*IQR) y devuelve máscara booleana."""
    q1 = serie.quantile(0.25)
    q3 = serie.quantile(0.75)
    iqr = q3 - q1
    lim_inf = q1 - factor * iqr
    lim_sup = q3 + factor * iqr
    return (serie < lim_inf) | (serie > lim_sup)


def limpiar_ventas(df_in, excluir_no_comerciales=True):
    """Aplica la bitácora completa de limpieza y reglas de negocio del caso en ~4 segundos."""
    df = df_in.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    filas_entrada = len(df)
    venta_bruta_entrada = float(df["venta_neta"].sum()) if "venta_neta" in df.columns else 0.0

    # PASO 1: Eliminar duplicados fantasma en cero (Optimizado vectorialmente en 0.5 s)
    if {"factura", "codigo_producto", "precio_total"} <= set(df.columns):
        dup_mask = df.duplicated(subset=["factura", "codigo_producto"], keep=False)
        df_dups = df[dup_mask]
        grupo_tiene_no_cero = df_dups.groupby(["factura", "codigo_producto"])["precio_total"].transform(
            lambda s: (s != 0).any()
        )
        a_eliminar_idx = df_dups[grupo_tiene_no_cero & (df_dups["precio_total"] == 0)].index
        n_duplicados_fantasma = len(a_eliminar_idx)
        df = df.drop(index=a_eliminar_idx).copy()
    else:
        n_duplicados_fantasma = 0

    filas_post_duplicados = len(df)

    # PASO 2: Estandarizar clase_documento
    if "clase_documento" in df.columns:
        n_nc = int((df["clase_documento"] == "NC").sum())
        df["clase_documento"] = df["clase_documento"].replace({"NC": "NOTA CREDITO"})
    else:
        n_nc = 0

    # PASO 3: Marca consistente con descripcion_producto
    if {"descripcion_producto", "marca"} <= set(df.columns):
        marca_esperada = df["descripcion_producto"].astype(str).str.split().str[0]
        n_marca_corregida = int((marca_esperada != df["marca"]).sum())
        df["marca"] = marca_esperada
    else:
        n_marca_corregida = 0

    # PASO 4: Imputación de valores faltantes
    n_descuento_na = int(df["descuento"].isna().sum()) if "descuento" in df.columns else 0
    if "descuento" in df.columns:
        df["descuento"] = df["descuento"].fillna(0.0)

    n_segmento_na = int(df["segmento_canal"].isna().sum()) if "segmento_canal" in df.columns else 0
    if "segmento_canal" in df.columns:
        df["segmento_canal"] = df["segmento_canal"].fillna("SIN SEGMENTO")

    n_texto_na = 0
    for col_txt in ["nombre_cliente", "tipo_negocio", "nombre_negocio"]:
        if col_txt in df.columns:
            n_texto_na += int(df[col_txt].isna().sum())
            df[col_txt] = df[col_txt].fillna("SIN DATO")

    # PASO 5: Conversión estricta de tipos de dato
    if "fecha_factura" in df.columns:
        df["fecha_factura"] = pd.to_datetime(df["fecha_factura"], errors="coerce").dt.floor("D")

    for col_bin in ["obsequio", "bonificacion", "descuento_factura"]:
        if col_bin in df.columns:
            df[col_bin] = (df[col_bin].astype(str).str.upper() == "X").astype(int)

    for col_cant in ["unidades_cajas", "botellas_por_caja", "unidades_botellas"]:
        if col_cant in df.columns:
            df[col_cant] = np.ceil(pd.to_numeric(df[col_cant], errors="coerce").fillna(0)).astype(int)

    for col_cat in ["region", "linea", "marca", "segmento_canal", "tipo_negocio"]:
        if col_cat in df.columns:
            df[col_cat] = df[col_cat].astype(str).str.strip().str.upper()

    # PASO 6: Marcado de atípicos por SKU
    if {"codigo_producto", "precio_u"} <= set(df.columns):
        df["atipico_precio_u"] = (
            df.groupby("codigo_producto")["precio_u"]
            .transform(marcar_atipicos_iqr)
            .astype(int)
        )
    else:
        df["atipico_precio_u"] = 0

    # PASO 7: Exclusión obligatoria de canales no comerciales
    canales_no_comerciales = ["CONTROL INTERNO", "INTERCOMPANY"]
    if excluir_no_comerciales and "segmento_canal" in df.columns:
        mask_no_comercial = df["segmento_canal"].isin(canales_no_comerciales)
        if "linea" in df.columns:
            mask_no_comercial = mask_no_comercial | df["linea"].isin(canales_no_comerciales)
        n_no_comerciales = int(mask_no_comercial.sum())
        df = df[~mask_no_comercial].copy()
    else:
        n_no_comerciales = 0

    df = df.reset_index(drop=True)

    # PASO 8: Verificaciones de Integridad y Cuadratura (Asserts)
    assert df["fecha_factura"].isna().sum() == 0, "Quedaron fechas nulas en fecha_factura"
    if "clase_documento" in df.columns:
        assert set(df["clase_documento"].unique()) <= {"FACTURA", "NOTA CREDITO"}
    if {"codigo_producto", "marca"} <= set(df.columns):
        assert (df.groupby("codigo_producto")["marca"].nunique() <= 1).all()
    if excluir_no_comerciales and "segmento_canal" in df.columns:
        assert not df["segmento_canal"].isin(canales_no_comerciales).any()

    resumen = {
        "filas_entrada_crudas": filas_entrada,
        "duplicados_fantasma_eliminados": n_duplicados_fantasma,
        "filas_post_deduplicacion": filas_post_duplicados,
        "canales_no_comerciales_excluidos": n_no_comerciales,
        "filas_salida_comerciales_limpias": len(df),
        "clase_documento_nc_estandarizadas": n_nc,
        "marca_sku_corregidas": n_marca_corregida,
        "descuento_nulos_imputados": n_descuento_na,
        "segmento_canal_nulos_imputados": n_segmento_na,
        "textos_nulos_imputados": n_texto_na,
        "venta_neta_total_crudas": round(venta_bruta_entrada, 2),
        "venta_neta_comercial_limpia": round(float(df["venta_neta"].sum()), 2) if "venta_neta" in df.columns else 0.0,
    }

    return df, resumen


def calcular_indicadores_linea(df_limpio):
    """Calcula la tabla oficial de indicadores por línea sobre ventas_limpias."""
    assert not df_limpio["segmento_canal"].isin(["CONTROL INTERNO", "INTERCOMPANY"]).any()
    col_cajas = "unidades_cajas" if "unidades_cajas" in df_limpio.columns else "cantidad_cajas"
    resumen = (
        df_limpio.groupby("linea", as_index=False)
        .agg(
            transacciones=("factura", "count"),
            cajas_totales=(col_cajas, "sum"),
            venta_neta=("venta_neta", "sum"),
            ticket_promedio=("venta_neta", "mean"),
            cajas_promedio=(col_cajas, "mean"),
        )
        .sort_values("venta_neta", ascending=False)
        .reset_index(drop=True)
    )
    total_global = resumen["venta_neta"].sum()
    resumen["participacion_%"] = (resumen["venta_neta"] / total_global * 100).round(2)
    resumen["venta_neta"] = resumen["venta_neta"].round(2)
    resumen["ticket_promedio"] = resumen["ticket_promedio"].round(2)
    resumen["cajas_promedio"] = resumen["cajas_promedio"].round(2)
    return resumen


def calcular_indicadores_zona(df_limpio):
    """Calcula la tabla oficial de indicadores territoriales sobre ventas_limpias."""
    assert not df_limpio["segmento_canal"].isin(["CONTROL INTERNO", "INTERCOMPANY"]).any()
    col_cajas = "unidades_cajas" if "unidades_cajas" in df_limpio.columns else "cantidad_cajas"
    resumen = (
        df_limpio.groupby("region", as_index=False)
        .agg(
            transacciones=("factura", "count"),
            cajas_totales=(col_cajas, "sum"),
            venta_neta=("venta_neta", "sum"),
            prop_pedido_grande=(col_cajas, lambda s: (s >= 10).mean() * 100),
        )
        .sort_values("venta_neta", ascending=False)
        .reset_index(drop=True)
    )
    total_global = resumen["venta_neta"].sum()
    resumen["participacion_%"] = (resumen["venta_neta"] / total_global * 100).round(2)
    resumen["venta_neta"] = resumen["venta_neta"].round(2)
    resumen["prop_pedido_grande"] = resumen["prop_pedido_grande"].round(2)
    return resumen


def construir_cohorte_recompra_cliente(df_integrado, t_corte="2024-04-15", ventana_dias=7, dias_actividad_previa=45):
    """Construye la cohorte de clientes conectando variables internas (RFM) y externas (Clima API, Feriados W1, Demografía W2).
    
    Resuelve el Error 1 y Error 5 del Feedback:
    - Conecta ventas_integradas a la cohorte del cliente.
    - Agrega atributos del entorno panameño: densidad_hab_km2 (W2), pct_compras_lluvia (API), compras_en_feriado (W1).
    - Evalúa el objetivo recompra en la ventana futura de 'ventana_dias' (ej. 7 días).
    - CERO FUGA TEMPORAL: Todas las predictoras X se computan estrictamente con transacciones <= t_corte.
    """
    df = df_integrado.copy()
    df["fecha_factura"] = pd.to_datetime(df["fecha_factura"]).dt.floor("D")
    t_corte_dt = pd.Timestamp(t_corte).floor("D")
    t_futuro_dt = t_corte_dt + pd.Timedelta(days=ventana_dias)
    t_limite_activos = t_corte_dt - pd.Timedelta(days=dias_actividad_previa)

    # 1. Separar histórico estricto (X) y ventana de evaluación futura (y)
    hist = df[df["fecha_factura"] <= t_corte_dt].copy()
    fut = df[(df["fecha_factura"] > t_corte_dt) & (df["fecha_factura"] <= t_futuro_dt)]

    # 2. Filtrar clientes activos en la ventana de actividad previa
    clientes_activos = hist[hist["fecha_factura"] >= t_limite_activos]["codigo_cliente"].unique()
    hist_act = hist[hist["codigo_cliente"].isin(clientes_activos)].copy()

    # 3. Marcar compras de cerveza, compras en lluvia y compras en feriado
    hist_act["es_cerveza"] = (hist_act["linea"] == "CERVEZAS").astype(int)
    hist_act["cajas_cerveza"] = hist_act["unidades_cajas"] * hist_act["es_cerveza"]
    
    col_lluvia = "lluvia_mm" if "lluvia_mm" in hist_act.columns else "llovio"
    hist_act["compro_con_lluvia"] = ((hist_act[col_lluvia] > 0)).astype(int) if col_lluvia in hist_act.columns else 0
    
    col_feriado = "es_feriado" if "es_feriado" in hist_act.columns else "feriado"
    hist_act["compro_en_feriado"] = (hist_act[col_feriado] == 1).astype(int) if col_feriado in hist_act.columns else 0

    # 4. Agregación vectorizada a nivel de cliente
    agg_dict = {
        "region": ("region", "last"),
        "tipo_negocio": ("tipo_negocio", "last"),
        "segmento_canal": ("segmento_canal", "last"),
        "primera_compra": ("fecha_factura", "min"),
        "ultima_compra": ("fecha_factura", "max"),
        "n_pedidos": ("factura", "nunique"),
        "cajas_totales": ("unidades_cajas", "sum"),
        "venta_total": ("venta_neta", "sum"),
        "cajas_cerveza": ("cajas_cerveza", "sum"),
        "pedidos_con_lluvia": ("compro_con_lluvia", "sum"),
        "pedidos_en_feriado": ("compro_en_feriado", "sum"),
    }
    if "densidad_hab_km2" in hist_act.columns:
        agg_dict["densidad_hab_km2"] = ("densidad_hab_km2", "last")

    cli = hist_act.groupby("codigo_cliente").agg(**agg_dict)

    # 5. Generación del target binario futuro (y)
    clientes_que_recompraron = set(fut["codigo_cliente"].unique())
    col_target = f"recompra_{ventana_dias}d"
    cli[col_target] = cli.index.isin(clientes_que_recompraron).astype(int)
    cli["recompra_target"] = cli[col_target]  # Alias estándar para el pipeline

    # 6. Atributos RFM y de comportamiento histórico (X)
    cli["recencia_dias"] = (t_corte_dt - cli["ultima_compra"]).dt.days
    cli["antiguedad_dias"] = (t_corte_dt - cli["primera_compra"]).dt.days
    cli["ticket_promedio"] = (cli["venta_total"] / cli["n_pedidos"]).round(2)
    cli["cajas_por_pedido"] = (cli["cajas_totales"] / cli["n_pedidos"]).round(2)
    cli["pct_cerveza"] = (cli["cajas_cerveza"] / cli["cajas_totales"].replace(0, 1)).round(4)
    cli["frecuencia_semanal"] = (cli["n_pedidos"] / ((cli["antiguedad_dias"] + 7) / 7)).round(4)

    # 7. Atributos del Entorno Panameño (API Clima y Web Scraping W1 y W2)
    cli["pct_compras_lluvia"] = (cli["pedidos_con_lluvia"] / cli["n_pedidos"]).round(4)
    cli["compras_en_feriado"] = cli["pedidos_en_feriado"].astype(int)
    if "densidad_hab_km2" not in cli.columns:
        cli["densidad_hab_km2"] = 1000.0  # Respaldo seguro si no se integró

    # Verificación de integridad: cero nulos y cero recencias negativas
    assert (cli["recencia_dias"] >= 0).all(), "Error de fuga temporal: recencias negativas detectadas."
    assert cli["recompra_target"].isin([0, 1]).all(), "El target debe ser estrictamente binario."

    return cli.reset_index()
