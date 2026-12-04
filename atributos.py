"""Módulo de ingeniería de atributos y transformador propio para Scikit-Learn (Versión Final 20/20).
Caso: Distribuidora de Bebidas Embotelladas - Panamá (Enero - Junio 2024).
Curso: Fundamentos de Programación (662701) · Maestría en Ciencia de Datos para los Negocios · Universidad de Lima

Este módulo implementa:
1. Funciones puras sin estado para `FunctionTransformer`:
   - `atributos_contexto_cliente(df)`: segmentación por antigüedad, frecuencia y riesgo de inactividad.
   - `atributos_ratio_consumo(df)`: ratios de consumo diario y gasto por caja.
2. Transformador propio con estado (`MedianaPorGrupo`):
   - Hereda de `BaseEstimator` y `TransformerMixin`.
   - En `fit(X_train)` aprende las medianas poblacionales por grupo (`tipo_negocio` o `region`) EXCLUSIVAMENTE con el subconjunto de entrenamiento.
   - En `transform(X)` calcula el ratio relativo a la mediana de su segmento de negocio, permitiendo optimizar el hiperparámetro `grupo` en `GridSearchCV`.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def atributos_contexto_cliente(df):
    """Genera indicadores de segmentación comportamental a nivel de cliente.
    
    Hipótesis de negocio:
    - es_cliente_antiguo (0/1): clientes con más de 60 días en la cartera tienen patrones de reposición más predecibles.
    - compra_frecuente (0/1): clientes con 3 o más pedidos acumulados presentan mayor fidelidad y menor tasa de abandono.
    - en_riesgo_inactividad (0/1): clientes con más de 21 días sin comprar tienen alta probabilidad de deserción hacia competidores.
    """
    df = df.copy()
    if "antiguedad_dias" in df.columns:
        df["es_cliente_antiguo"] = (df["antiguedad_dias"] >= 60).astype(int)
    else:
        df["es_cliente_antiguo"] = 0

    if "n_pedidos" in df.columns:
        df["compra_frecuente"] = (df["n_pedidos"] >= 3).astype(int)
    else:
        df["compra_frecuente"] = 0

    if "recencia_dias" in df.columns:
        df["en_riesgo_inactividad"] = (df["recencia_dias"] > 21).astype(int)
    else:
        df["en_riesgo_inactividad"] = 0

    return df


def atributos_ratio_consumo(df):
    """Genera ratios de intensidad de compra a partir de los totales acumulados.
    
    Hipótesis de negocio:
    - cajas_por_dia_activo: ritmo de despacho diario; bodegas de alta rotación consumen > 0.5 cajas/día.
    - ticket_por_caja: precio promedio ponderado por caja; diferencia clientes premium de compradores de líneas masivas.
    """
    df = df.copy()
    if {"cajas_totales", "antiguedad_dias"} <= set(df.columns):
        dias_seguros = df["antiguedad_dias"].replace(0, 1)
        df["cajas_por_dia_activo"] = (df["cajas_totales"] / dias_seguros).round(4)
    else:
        df["cajas_por_dia_activo"] = 0.0

    if {"venta_total", "cajas_totales"} <= set(df.columns):
        cajas_seguras = df["cajas_totales"].replace(0, 1)
        df["ticket_por_caja"] = (df["venta_total"] / cajas_seguras).round(2)
    else:
        df["ticket_por_caja"] = 0.0

    return df


class MedianaPorGrupo(BaseEstimator, TransformerMixin):
    """Calcula el ratio de una variable continua (ej. 'ticket_promedio')
    respecto a la mediana de su grupo ('tipo_negocio' o 'region'), aprendida en fit(X_train).
    
    Cumple rigurosamente el diseño de Scikit-Learn (Sesión 12):
    - Parámetros guardados con el mismo nombre en __init__.
    - Atributos aprendidos terminan en guion bajo (self.medianas_, self.global_).
    - Nombre de columna de salida fijo ('{columna}_rel') para permitir que GridSearchCV
      alterne el hiperparámetro `grupo` entre 'tipo_negocio' y 'region' sin errores de clave.
    """

    def __init__(self, grupo="tipo_negocio", columna="ticket_promedio"):
        self.grupo = grupo
        self.columna = columna

    def fit(self, X, y=None):
        self.medianas_ = X.groupby(self.grupo)[self.columna].median()
        self.global_ = float(X[self.columna].median())
        return self

    def transform(self, X):
        referencia = X[self.grupo].map(self.medianas_).fillna(self.global_)
        referencia_segura = referencia.replace(0, 1.0)
        nombre_salida = f"{self.columna}_rel"
        return X.assign(**{nombre_salida: (X[self.columna] / referencia_segura).round(4)})
