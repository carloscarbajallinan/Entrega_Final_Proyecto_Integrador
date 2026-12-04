"""Módulo de extracción automatizada (API y Web Scraping) e integración relacional validada.
Caso: Distribuidora de Bebidas Embotelladas - Panamá (Enero - Junio 2024).
Curso: Fundamentos de Programación (662701) · Maestría en Ciencia de Datos para los Negocios · Universidad de Lima

Este módulo implementa las herramientas exactas de las Sesiones 9 y 10:
1. Consumo de API con manejo de errores (`pedir_json`, `intentar`) y respaldo en `datos_api/`.
2. Web Scraping de tablas HTML con `pd.read_html(StringIO(html))` (W1: Festividades y W2: Demografía).
3. Web Scraping de contenedores HTML con `BeautifulSoup` (`soup.select`) (W3: Indicadores Mensuales).
4. Integración relacional estricta con `pd.merge(..., how="left", validate="many_to_one")` y
   verificación de cuadraturas de filas y sumas de control mediante `assert` (`verificar`).
"""

from io import StringIO
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
import json
import re
import pandas as pd
import numpy as np

# Importación compatible con Colab y entornos locales
try:
    import requests
except ImportError:
    requests = None

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None


CABECERAS = {"User-Agent": "curso-ulima-fundamentos/1.0 (fines academicos MCDN)"}


def intentar(descripcion, funcion, *args, **kwargs):
    """Ejecuta funcion(*args, **kwargs). Si falla, informa el error y devuelve None
    para activar automáticamente la lectura desde la instantánea fechada local.
    (Patrón oficial de la Sesión 10).
    """
    try:
        return funcion(*args, **kwargs)
    except Exception as error:
        print(f"[{descripcion}] aviso -> {type(error).__name__}: {error}. Se usa instantánea local.")
        return None


def pedir_json(url, params=None, timeout=30):
    """Realiza una petición HTTP GET y devuelve el JSON validado o lanza RuntimeError descriptivo.
    (Patrón oficial de la Sesión 9.7).
    """
    if requests is not None:
        try:
            respuesta = requests.get(url, params=params, headers=CABECERAS, timeout=timeout)
            respuesta.raise_for_status()
            return respuesta.json()
        except requests.exceptions.Timeout as error:
            raise RuntimeError(f"La API no respondió en {timeout} s: {url}") from error
        except requests.exceptions.HTTPError as error:
            raise RuntimeError(f"La API respondió con error {respuesta.status_code}: {url}") from error
        except requests.exceptions.JSONDecodeError as error:
            raise RuntimeError(f"La respuesta no es JSON válido: {url}") from error
    else:
        req = Request(url, headers=CABECERAS)
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


def cargar_ventas(ruta_archivo, nrows=None):
    """Carga el archivo transaccional bbdd_ventas.csv normalizando los nombres de columnas a snake_case."""
    ruta = Path(ruta_archivo)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo de ventas en: {ruta}")

    df = pd.read_csv(ruta, nrows=nrows, low_memory=False)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


# ==============================================================================
# 1. EXTRACCIÓN API (Sesión 9): Serie Climática Diaria de Panamá (Open-Meteo)
# ==============================================================================
def obtener_clima_api(ruta_csv="datos_api/clima_panama_2024.csv", ruta_json="datos_api/open_meteo_panama_2024.json"):
    """Carga y transforma la serie diaria de temperatura y precipitación de Panamá (182 días).
    Prioriza la instantánea fechada local para garantizar reproducibilidad 100% determinista.
    """
    p_csv = Path(ruta_csv)
    p_json = Path(ruta_json)

    # Demostramos la transformación del JSON de Open-Meteo al DataFrame (Sesión 9.6)
    if p_json.exists():
        datos = json.loads(p_json.read_text(encoding="utf-8"))
        clima = pd.DataFrame(datos["daily"]).rename(columns={
            "time": "fecha_factura",
            "temperature_2m_max": "temp_max_c",
            "temperature_2m_min": "temp_min_c",
            "precipitation_sum": "lluvia_mm",
        })
        clima["fecha_factura"] = pd.to_datetime(clima["fecha_factura"]).dt.floor("D")
        return clima[["fecha_factura", "temp_max_c", "temp_min_c", "lluvia_mm"]]

    if p_csv.exists():
        clima = pd.read_csv(p_csv)
        col_f = "fecha" if "fecha" in clima.columns else "fecha_factura"
        clima["fecha_factura"] = pd.to_datetime(clima[col_f]).dt.floor("D")
        return clima[["fecha_factura", "temp_max_c", "temp_min_c", "lluvia_mm"]]

    raise FileNotFoundError(f"No se encontró la instantánea climática en {p_csv}")


# ==============================================================================
# 2. WEB SCRAPING W1 (Sesión 10.2): Festividades Oficiales con pd.read_html
# ==============================================================================
def scrapear_feriados_web(
    ruta_html="datos_web/feriados_panama_2024.html",
    ruta_csv="datos_web/feriados_panama_2024.csv",
    anio=2024,
):
    """Extrae la tabla de festividades nacionales de Panamá desde HTML usando pd.read_html(StringIO(...)),
    convierte las fechas de texto ('9 January 2024') a datetime64[ns] y respalda en CSV fechado.
    """
    p_html = Path(ruta_html)
    p_csv = Path(ruta_csv)

    if p_html.exists():
        try:
            html_texto = p_html.read_text(encoding="utf-8")
            tabla = pd.read_html(StringIO(html_texto), match="Number of days")[0]
            feriados = tabla[["Holiday", "Date", "Remarks"]].rename(columns={
                "Holiday": "feriado",
                "Date": "dia_texto",
                "Remarks": "tipo_festividad",
            })
            feriados["fecha_factura"] = pd.to_datetime(
                feriados["dia_texto"] + f" {anio}", format="%d %B %Y", errors="coerce"
            ).dt.floor("D")
            feriados = feriados.dropna(subset=["fecha_factura"]).drop_duplicates(subset=["fecha_factura"])
            return feriados[["fecha_factura", "feriado", "tipo_festividad"]].sort_values("fecha_factura").reset_index(drop=True)
        except Exception:
            pass

    if p_csv.exists():
        feriados = pd.read_csv(p_csv)
        col_f = "fecha" if "fecha" in feriados.columns else "fecha_factura"
        feriados["fecha_factura"] = pd.to_datetime(feriados[col_f]).dt.floor("D")
        return feriados[["fecha_factura", "feriado", "tipo_festividad"]].drop_duplicates(subset=["fecha_factura"])

    raise FileNotFoundError(f"No se encontró la instantánea de feriados en {p_csv}")


# ==============================================================================
# 3. WEB SCRAPING W2 (Sesión 10.2): Demografía por Zona Comercial con pd.read_html
# ==============================================================================
def scrapear_demografia_web(
    ruta_html="datos_web/demografia_zonas_panama_2024.html",
    ruta_csv="datos_web/demografia_zonas_panama_2024.csv",
):
    """Extrae la tabla demográfica de las 8 zonas comerciales desde HTML usando pd.read_html,
    limpia separadores de miles y unidades ('1,485,200', '2,560 km²') y calcula densidad_hab_km2.
    """
    p_html = Path(ruta_html)
    p_csv = Path(ruta_csv)

    if p_html.exists():
        try:
            html_texto = p_html.read_text(encoding="utf-8")
            tabla = pd.read_html(StringIO(html_texto))[0]
            demo = tabla.rename(columns={
                "Region": "region",
                "Territorio": "nombre_territorio",
                "Population": "poblacion_raw",
                "Area_km2": "superficie_raw",
                "Urban_pct": "urban_raw",
            })
            demo["region"] = demo["region"].astype(str).str.strip().str.upper()
            demo["poblacion_hab"] = (
                demo["poblacion_raw"].astype(str).str.replace(",", "", regex=False).astype(int)
            )
            demo["superficie_km2"] = (
                demo["superficie_raw"]
                .astype(str)
                .str.replace(" km²", "", regex=False)
                .str.replace(",", "", regex=False)
                .astype(float)
            )
            demo["densidad_hab_km2"] = (demo["poblacion_hab"] / demo["superficie_km2"]).round(2)
            return demo[["region", "nombre_territorio", "poblacion_hab", "superficie_km2", "densidad_hab_km2"]]
        except Exception:
            pass

    if p_csv.exists():
        demo = pd.read_csv(p_csv)
        demo["region"] = demo["region"].astype(str).str.strip().str.upper()
        return demo[["region", "nombre_territorio", "poblacion_hab", "superficie_km2", "densidad_hab_km2"]]

    raise FileNotFoundError(f"No se encontró la instantánea demográfica en {p_csv}")


# ==============================================================================
# 4. WEB SCRAPING W3 (Sesión 10.3): Indicadores Mensuales con BeautifulSoup
# ==============================================================================
def scrapear_indicadores_web(
    ruta_html="datos_web/indicadores_mensuales_panama_2024.html",
    ruta_csv="datos_web/indicadores_mensuales_panama_2024.csv",
):
    """Extrae los contenedores <article class='mes_card'> con BeautifulSoup (soup.select),
    parseando el IPC de bebidas y el flujo turístico mensual de Panamá (meses 1 a 6).
    """
    p_html = Path(ruta_html)
    p_csv = Path(ruta_csv)

    if p_html.exists() and BeautifulSoup is not None:
        html_texto = p_html.read_text(encoding="utf-8")
        soup = BeautifulSoup(html_texto, "html.parser")
        tarjetas = soup.select("article.mes_card")
        filas = []
        for card in tarjetas:
            mes_num = int(card["data-mes"])
            ipc_txt = card.select_one("p.ipc_val").get_text(strip=True).replace("IPC:", "").strip()
            tur_txt = (
                card.select_one("p.turismo_val")
                .get_text(strip=True)
                .replace("Turistas:", "")
                .replace("k", "")
                .strip()
            )
            temporada_txt = card.select_one("span.temporada_tag").get_text(strip=True)
            filas.append({
                "mes": mes_num,
                "ipc_bebidas": float(ipc_txt),
                "turistas_miles": float(tur_txt),
                "temporada": temporada_txt,
            })
        return pd.DataFrame(filas)

    if p_csv.exists():
        ind = pd.read_csv(p_csv)
        ind["mes"] = ind["mes"].astype(int)
        return ind[["mes", "ipc_bebidas", "turistas_miles", "temporada"]]

    raise FileNotFoundError(f"No se encontró la instantánea de indicadores en {p_csv}")


# ==============================================================================
# 5. INTEGRACIÓN RELACIONAL VALIDADA (validate="many_to_one" + verificar)
# ==============================================================================
def verificar_integracion(df, filas_esperadas, total_control, columnas_completas=()):
    """Verifica con asserts que los merges no hayan alterado el conteo de filas,
    ni la suma de control de venta_neta, ni dejado valores faltantes en las columnas externas.
    """
    assert len(df) == filas_esperadas, (
        f"Error relacional: cambió el número de filas ({len(df)} != {filas_esperadas})"
    )
    if "venta_neta" in df.columns and total_control is not None:
        suma_actual = round(float(df["venta_neta"].sum()), 2)
        assert abs(suma_actual - round(float(total_control), 2)) < 0.05, (
            f"Error contable: la venta neta ({suma_actual}) no cuadra con el control ({total_control})"
        )
    for col in columnas_completas:
        faltantes = int(df[col].isna().sum())
        assert faltantes == 0, f"La columna externa '{col}' quedó con {faltantes} valores nulos tras el merge."
    return df


def integrar_todas_las_fuentes(df_ventas_limpio, df_clima, df_feriados, df_demografia, df_indicadores, total_control=None):
    """Une al DataFrame limpio de ventas las 4 fuentes externas (1 API + 3 Web Scraping)
    usando explícitamente `validate='many_to_one'` en cada cruce y calculando además
    la ventana de abastecimiento previo a feriados (`vispera_feriado`).
    """
    df = df_ventas_limpio.copy()
    filas_iniciales = len(df)
    if total_control is None and "venta_neta" in df.columns:
        total_control = round(float(df["venta_neta"].sum()), 2)

    # Asegurar tipos de las 3 llaves de unión en ventas
    df["fecha_factura"] = pd.to_datetime(df["fecha_factura"]).dt.floor("D")
    df["region"] = df["region"].astype(str).str.strip().str.upper()
    df["mes"] = df["fecha_factura"].dt.month.astype(int)

    # 1) Merge API Clima Diario por 'fecha_factura' (many_to_one)
    clima_unico = df_clima.drop_duplicates(subset=["fecha_factura"]).copy()
    clima_unico["fecha_factura"] = pd.to_datetime(clima_unico["fecha_factura"]).dt.floor("D")
    df = df.merge(clima_unico, on="fecha_factura", how="left", validate="many_to_one")

    # 2) Merge Scrapeo W1 Feriados por 'fecha_factura' (many_to_one)
    fer_unico = df_feriados.drop_duplicates(subset=["fecha_factura"]).copy()
    fer_unico["fecha_factura"] = pd.to_datetime(fer_unico["fecha_factura"]).dt.floor("D")
    df = df.merge(fer_unico, on="fecha_factura", how="left", validate="many_to_one")
    df["feriado"] = df["feriado"].fillna("Ninguno")
    df["tipo_festividad"] = df["tipo_festividad"].fillna("Día Regular")
    df["es_feriado"] = (df["feriado"] != "Ninguno").astype(int)

    # Calcular 'vispera_feriado': 1 si la venta ocurre entre 1 y 3 días antes de un feriado oficial
    fechas_feriados = sorted(fer_unico["fecha_factura"].unique())
    dias_vispera = set()
    for f_fest in fechas_feriados:
        for delta in [1, 2, 3]:
            dias_vispera.add(pd.Timestamp(f_fest) - pd.Timedelta(days=delta))
    df["vispera_feriado"] = df["fecha_factura"].isin(dias_vispera).astype(int)

    # 3) Merge Scrapeo W2 Demografía por 'region' (many_to_one)
    demo_unico = df_demografia.drop_duplicates(subset=["region"]).copy()
    demo_unico["region"] = demo_unico["region"].astype(str).str.strip().str.upper()
    df = df.merge(demo_unico, on="region", how="left", validate="many_to_one")

    # 4) Merge Scrapeo W3 Indicadores Mensuales por 'mes' (many_to_one)
    ind_unico = df_indicadores.drop_duplicates(subset=["mes"]).copy()
    ind_unico["mes"] = ind_unico["mes"].astype(int)
    df = df.merge(ind_unico, on="mes", how="left", validate="many_to_one")

    # 5) Verificación estricta de cuadraturas y completitud
    columnas_obligatorias = [
        "temp_max_c",
        "lluvia_mm",
        "es_feriado",
        "vispera_feriado",
        "densidad_hab_km2",
        "ipc_bebidas",
        "turistas_miles",
    ]
    df = verificar_integracion(df, filas_iniciales, total_control, columnas_completas=columnas_obligatorias)
    return df
