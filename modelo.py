"""Funciones compartidas por el entrenamiento y la demo."""
import numpy as np
import pandas as pd

VARIABLES = ["edad_meses", "sexo", "area", "altitud", "quintil_riqueza", "educacion_madre"]

NOMBRES = {
    "edad_meses": "Edad del niño",
    "sexo": "Sexo",
    "area": "Área de residencia",
    "altitud": "Altitud del hogar",
    "quintil_riqueza": "Nivel económico del hogar",
    "educacion_madre": "Educación de la madre",
}

# Valor de referencia de cada variable para la explicación
# (se reemplaza por la mediana de los datos al entrenar).
REFERENCIA_POR_DEFECTO = {
    "edad_meses": 20, "sexo": 1, "area": 1, "altitud": 500,
    "quintil_riqueza": 3, "educacion_madre": 2,
}


def explicar(modelo, caso: dict, referencia: dict) -> pd.DataFrame:
    """Explica una predicción individual.

    Para cada variable, reemplaza el valor del niño por el valor de referencia
    (un niño "típico") y mide cuánto cambia el riesgo. Si el riesgo baja al
    reemplazarla, esa variable estaba aumentando el riesgo del niño.
    Es un método sencillo e independiente del modelo (análisis de oclusión).
    """
    x = pd.DataFrame([caso])[VARIABLES]
    riesgo = modelo.predict_proba(x)[0, 1]
    filas = []
    for v in VARIABLES:
        x_ref = x.copy()
        x_ref[v] = referencia[v]
        aporte = riesgo - modelo.predict_proba(x_ref)[0, 1]
        filas.append({"clave": v, "variable": NOMBRES[v], "aporte": aporte})
    return pd.DataFrame(filas).sort_values("aporte", key=np.abs, ascending=False)


def nivel_riesgo(riesgo: float) -> tuple[str, str, str]:
    """Devuelve (nivel, color, acción sugerida) según el riesgo estimado."""
    if riesgo >= 0.6:
        return "ALTO", "red", "Priorizar la medición de hemoglobina en esta visita."
    if riesgo >= 0.4:
        return ("MEDIO", "orange",
                "Programar la medición de hemoglobina y reforzar la consejería nutricional.")
    return "BAJO", "green", "Continuar con los controles CRED de rutina."


# Orientación de apoyo para cada factor que eleva el riesgo.
# Son mensajes generales de consejería, no indicaciones médicas.
ORIENTACION = {
    "edad_meses": "Está en la etapa de mayor riesgo (primeros dos años): verificar que reciba "
                  "su suplemento de hierro y sus controles CRED según la norma técnica vigente del MINSA.",
    "area": "Zona rural: coordinar seguimiento con el agente comunitario o una visita domiciliaria.",
    "altitud": "En zonas altas la anemia es más frecuente: priorizar la medición de hemoglobina "
               "con el ajuste por altitud.",
    "quintil_riqueza": "Hogar con pocos recursos: orientar sobre alimentos ricos en hierro de bajo costo "
                       "(sangrecita, hígado, bazo) e informar sobre programas sociales disponibles.",
    "educacion_madre": "Usar consejería práctica y visual, por ejemplo sesiones demostrativas "
                       "de preparación de alimentos.",
}


def factor_aplica(clave: str, caso: dict | None) -> bool:
    """Comprueba que el dato del niño cumpla de verdad la condición del mensaje.

    Evita, por ejemplo, decir "edad menor de dos años" a un niño de 26 meses
    o "zona rural" a un niño urbano cuando el modelo da un aporte positivo
    por una combinación poco común de datos.
    """
    if caso is None:
        return True
    reglas = {
        "edad_meses": caso["edad_meses"] < 24,
        "area": caso["area"] == 2,
        "altitud": caso["altitud"] >= 2500,
        "quintil_riqueza": caso["quintil_riqueza"] <= 2,
        "educacion_madre": caso["educacion_madre"] <= 1,
    }
    return reglas.get(clave, False)


def orientaciones(explicacion: pd.DataFrame, umbral: float = 0.03, caso: dict | None = None) -> list[str]:
    """Mensajes de apoyo para los factores que suben el riesgo más que el umbral."""
    return [ORIENTACION[f.clave] for f in explicacion.itertuples()
            if f.aporte >= umbral and f.clave in ORIENTACION and factor_aplica(f.clave, caso)]


def curva_edad(modelo, caso: dict) -> pd.DataFrame:
    """Riesgo estimado del mismo niño si tuviera de 6 a 35 meses (lo demás igual)."""
    filas = pd.DataFrame([{**caso, "edad_meses": e} for e in range(6, 36)])[VARIABLES]
    return pd.DataFrame({"Edad (meses)": filas["edad_meses"],
                         "Riesgo (%)": modelo.predict_proba(filas)[:, 1] * 100})


def datos_sinteticos(n: int = 4000, semilla: int = 7) -> pd.DataFrame:
    """Datos SIMULADOS solo para probar que el código funciona.
    No sirven para el informe: los resultados deben salir de la ENDES real."""
    r = np.random.default_rng(semilla)
    df = pd.DataFrame({
        "edad_meses": r.integers(6, 36, n),
        "sexo": r.integers(1, 3, n),
        "area": r.choice([1, 2], n, p=[0.7, 0.3]),
        "altitud": r.choice([100, 1500, 3000, 3900], n, p=[0.5, 0.15, 0.2, 0.15])
        + r.integers(-80, 80, n),
        "quintil_riqueza": r.integers(1, 6, n),
        "educacion_madre": r.choice([0, 1, 2, 3], n, p=[0.03, 0.22, 0.45, 0.30]),
    })
    logit = (0.4 - 0.07 * (df.edad_meses - 6) + 0.25 * (df.sexo == 1)
             + 0.35 * (df.area == 2) + 0.00025 * df.altitud
             - 0.2 * (df.quintil_riqueza - 3) - 0.2 * (df.educacion_madre - 2))
    df["anemia"] = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


# Las mismas orientaciones, redactadas para la zona (informe de la jornada)
ORIENTACION_ZONA = {
    "edad_meses": "Menores de dos años con riesgo elevado ({c}): verificar que reciban su suplemento "
                  "de hierro y sus controles CRED según la norma técnica vigente del MINSA.",
    "area": "Zona rural con riesgo elevado ({c}): coordinar su seguimiento con el agente "
            "comunitario o con visitas domiciliarias.",
    "altitud": "Zonas altas con riesgo elevado ({c}): priorizar su medición de hemoglobina "
               "con el ajuste por altitud.",
    "quintil_riqueza": "Hogares con pocos recursos ({c}): orientar a las familias sobre alimentos "
                       "ricos en hierro de bajo costo (sangrecita, hígado, bazo) y sobre programas sociales.",
    "educacion_madre": "Madres con poca educación formal ({c}): preferir consejería práctica "
                       "y visual, como sesiones demostrativas de preparación de alimentos.",
}


# ---------------------------------------------------------------- informe
ETIQUETA_FACTOR = {
    "edad_meses": "Edad menor de dos años",
    "area": "Residencia en zona rural",
    "altitud": "Vivienda en zona alta",
    "quintil_riqueza": "Hogar con pocos recursos",
    "educacion_madre": "Madre con poca o ninguna educación formal",
}


def informe_html(lista: pd.DataFrame, jornada: dict, nombre_modelo: str,
                 auc: float, sintetico: bool, ficticia: bool = False) -> str:
    """Informe de la jornada en HTML, listo para abrir en el navegador e imprimir como PDF.

    `lista` debe tener las columnas que guarda la demo, incluida «Factores»
    (claves de los factores que elevan el riesgo, separadas por comas).
    """
    from html import escape
    df = lista.sort_values("Riesgo (%)", ascending=False).reset_index(drop=True)
    n = len(df)
    conteo = {niv: int((df["Nivel"] == niv).sum()) for niv in ["ALTO", "MEDIO", "BAJO"]}
    pct = {k: (v / n * 100 if n else 0) for k, v in conteo.items()}

    # Factores que elevan el riesgo con más frecuencia
    freq = {}
    for celda in df["Factores"].fillna(""):
        for clave in filter(None, str(celda).split(",")):
            freq[clave] = freq.get(clave, 0) + 1
    factores = sorted(freq.items(), key=lambda kv: -kv[1])

    def barra(nivel, color):
        return (f"<div class='fila-barra'><span class='etq'>{nivel.capitalize()}</span>"
                f"<div class='barra'><div style='width:{pct[nivel]:.0f}%;background:{color}'></div></div>"
                f"<span class='num'>{conteo[nivel]} ({pct[nivel]:.0f} %)</span></div>")

    filas_factores = "".join(
        f"<tr><td>{escape(ETIQUETA_FACTOR.get(k, k))}</td><td class='c'>{c} de {n}</td>"
        f"<td class='c'>{c / n * 100:.0f} %</td></tr>" for k, c in factores) or \
        "<tr><td colspan='3'>Ningún factor elevó el riesgo de forma marcada.</td></tr>"

    # Recomendaciones para los factores presentes en al menos 30 % de los niños
    def ninos(c: int) -> str:
        return "1 niño" if c == 1 else f"{c} niños"

    recs = [ORIENTACION_ZONA[k].format(c=ninos(c)) for k, c in factores
            if k in ORIENTACION_ZONA and c / max(n, 1) >= 0.3]
    if conteo["ALTO"]:
        recs.insert(0, f"Medir la hemoglobina con prioridad a {ninos(conteo['ALTO'])} con riesgo alto "
                       "(primeros puestos de la lista).")
    if conteo["MEDIO"]:
        recs.insert(1 if conteo["ALTO"] else 0,
                    f"Programar la medición de hemoglobina de {ninos(conteo['MEDIO'])} con riesgo medio.")
    # Seguimiento: suplemento de hierro y CRED (columnas opcionales)
    col = lambda c: df[c] if c in df else pd.Series([""] * n)
    alto = df["Nivel"] == "ALTO"
    alto_sin_hierro = int((alto & (col("Suplemento de hierro") == "No")).sum())
    alto_hierro_ns = int((alto & (col("Suplemento de hierro") == "No sabe")).sum())
    sin_cred = int((col("CRED al día") == "No").sum())
    if alto_sin_hierro:
        recs.insert(1, f"Coordinar la entrega de suplemento de hierro a {ninos(alto_sin_hierro)} con riesgo alto "
                       + ("que no lo recibe." if alto_sin_hierro == 1 else "que no lo reciben."))
    if sin_cred:
        recs.append(f"Programar el control CRED de {ninos(sin_cred)} "
                    + ("que no lo tiene al día." if sin_cred == 1 else "que no lo tienen al día."))
    lista_recs = "".join(f"<li>{escape(r)}</li>" for r in recs)

    # Resumen por sector
    if "Sector" in df and n:
        g = df.groupby("Sector")["Nivel"]
        por_sector = pd.DataFrame({"n": g.size(), "alto": g.apply(lambda x: (x == "ALTO").sum()),
                                   "medio": g.apply(lambda x: (x == "MEDIO").sum()),
                                   "bajo": g.apply(lambda x: (x == "BAJO").sum())})
        por_sector["pct"] = por_sector["alto"] / por_sector["n"] * 100
        por_sector = por_sector.sort_values(["pct", "n"], ascending=False)
        filas_sector = "".join(
            f"<tr><td>{escape(str(sec))}</td><td class='c'>{int(r.n)}</td><td class='c'>{int(r.alto)}</td>"
            f"<td class='c'>{int(r.medio)}</td><td class='c'>{int(r.bajo)}</td>"
            f"<td><div class='barra'><div style='width:{r.pct:.0f}%;background:#c0392b'></div></div>"
            f"<span class='peq'>{r.pct:.0f} % con riesgo alto</span></td></tr>"
            for sec, r in por_sector.iterrows())
        sector_top = por_sector.index[0]
        if len(por_sector) > 1 and por_sector["alto"].iloc[0] > 0:
            recs_html_extra = (f"<p>El sector con mayor proporción de riesgo alto es <b>{escape(str(sector_top))}</b>: "
                               "conviene empezar las visitas por ahí.</p>")
        else:
            recs_html_extra = ""
    else:
        filas_sector, recs_html_extra = "", ""

    color_nivel = {"ALTO": "#c0392b", "MEDIO": "#d68910", "BAJO": "#1e8449"}
    alerta = lambda r, c: " style='background:#fbebeb;color:#c0392b;font-weight:bold'" if r.get(c) == "No" else ""
    filas_ninos = "".join(
        f"<tr><td class='c'>{i + 1}</td><td class='nw'>{escape(str(r['Código']))}</td>"
        f"<td>{escape(str(r.get('Sector', '')))}</td>"
        f"<td class='c'>{r['Edad (meses)']}</td><td>{escape(str(r['Sexo']))}</td>"
        f"<td class='c'>{r['Altitud']}</td>"
        f"<td class='c'><b>{r['Riesgo (%)']} %</b></td>"
        f"<td class='c' style='color:{color_nivel.get(r['Nivel'], '#000')}'><b>{r['Nivel']}</b></td>"
        f"<td class='c'{alerta(r, 'Suplemento de hierro')}>{escape(str(r.get('Suplemento de hierro', '')))}</td>"
        f"<td class='c'{alerta(r, 'CRED al día')}>{escape(str(r.get('CRED al día', '')))}</td>"
        f"<td>{escape(str(r.get('Factores principales', '')))}"
        f"{'<br><span class=peq><i>' + escape(str(r['Observaciones'])) + '</i></span>' if r.get('Observaciones') else ''}"
        f"</td></tr>"
        for i, r in df.iterrows())

    aviso = ("<p class='aviso'>Modelo entrenado con datos SIMULADOS: este informe es solo una demostración "
             "y no debe usarse para decisiones reales.</p>") if sintetico else ""
    if ficticia:
        aviso += ("<p class='aviso'><b>Jornada de demostración:</b> la lista incluye niños FICTICIOS generados por la "
                  "app con el botón «Cargar jornada de ejemplo». No corresponden a niños reales de la zona indicada.</p>")
    j = {k: escape(str(v)) if v else "—" for k, v in jornada.items()}
    auc_txt = f"{auc:.2f}".replace(".", ",")

    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>Informe de tamizaje de anemia · {j['zona']} · {j['fecha']}</title>
<style>
 body {{ font-family: Arial, sans-serif; color:#222; max-width: 900px; margin: 24px auto; padding: 0 24px; font-size: 13px; }}
 h1 {{ font-size: 20px; margin-bottom: 2px; }} h2 {{ font-size: 15px; margin-top: 22px; border-bottom: 2px solid #c0392b; padding-bottom: 3px; }}
 .sub {{ color:#666; margin-top:0; }}
 table {{ border-collapse: collapse; width: 100%; margin-top: 6px; }}
 th, td {{ border: 1px solid #ccc; padding: 5px 7px; text-align: left; vertical-align: top; }}
 th {{ background: #f4f4f4; }} td.c {{ text-align: center; }}
 .datos td {{ border: none; padding: 2px 8px 2px 0; }} .datos td:first-child {{ color:#666; width: 170px; }}
 .tarjetas {{ display:flex; gap:10px; margin-top:8px; }}
 .tarjeta {{ flex:1; border:1px solid #ddd; border-radius:8px; padding:10px; text-align:center; }}
 .tarjeta b {{ display:block; font-size: 24px; }}
 .fila-barra {{ display:flex; align-items:center; gap:8px; margin:5px 0; }}
 .etq {{ width:60px; }} .num {{ width:90px; }}
 .barra {{ flex:1; background:#eee; height:16px; border-radius:4px; overflow:hidden; }} .barra div {{ height:100%; }}
 .aviso {{ background:#fff4d6; border:1px solid #f0c36d; padding:8px; border-radius:6px; }}
 .peq {{ color:#666; font-size: 11px; }} .nw {{ white-space: nowrap; }}
 .nota {{ color:#666; font-size: 11px; margin-top: 24px; }}
 * {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
 @media print {{ body {{ margin: 0 auto; }} .noimprimir {{ display:none; }} tr {{ page-break-inside: avoid; }} }}
</style></head><body>
<p class="noimprimir" style="text-align:right"><button onclick="window.print()">Imprimir o guardar como PDF</button></p>
<h1>Informe de la jornada de tamizaje de anemia infantil</h1>
<p class="sub">Herramienta de apoyo basada en aprendizaje automático explicable · Prototipo académico</p>
{aviso}
<table class="datos">
 <tr><td>Zona o comunidad</td><td><b>{j['zona']}</b></td></tr>
 <tr><td>Establecimiento de salud</td><td>{j['establecimiento']}</td></tr>
 <tr><td>Responsable</td><td>{j['responsable']}</td></tr>
 <tr><td>Fecha</td><td>{j['fecha']}</td></tr>
 <tr><td>Niños evaluados</td><td>{n}</td></tr>
 <tr><td>Hora de cierre</td><td>{j['cierre']}</td></tr>
</table>

<h2>1. Resumen</h2>
<div class="tarjetas">
 <div class="tarjeta"><b>{n}</b>niños evaluados</div>
 <div class="tarjeta" style="border-color:#c0392b"><b style="color:#c0392b">{conteo['ALTO']}</b>riesgo alto</div>
 <div class="tarjeta" style="border-color:#d68910"><b style="color:#d68910">{conteo['MEDIO']}</b>riesgo medio</div>
 <div class="tarjeta" style="border-color:#1e8449"><b style="color:#1e8449">{conteo['BAJO']}</b>riesgo bajo</div>
</div>
<div style="margin-top:12px">{barra('ALTO', '#c0392b')}{barra('MEDIO', '#d68910')}{barra('BAJO', '#1e8449')}</div>

<h2>2. Factores que elevan el riesgo en la zona</h2>
<table><tr><th>Factor</th><th class="c">Niños afectados</th><th class="c">Porcentaje</th></tr>{filas_factores}</table>

<h2>3. Seguimiento</h2>
<div class="tarjetas">
 <div class="tarjeta" style="border-color:#c0392b"><b style="color:#c0392b">{alto_sin_hierro}</b>con riesgo alto y sin suplemento de hierro</div>
 <div class="tarjeta"><b>{alto_hierro_ns}</b>con riesgo alto y suplemento desconocido</div>
 <div class="tarjeta"><b>{sin_cred}</b>sin control CRED al día</div>
</div>

<h2>4. Riesgo por sector</h2>
<table><tr><th>Sector</th><th class="c">Niños</th><th class="c">Alto</th><th class="c">Medio</th><th class="c">Bajo</th><th style="width:35%">Proporción de riesgo alto</th></tr>{filas_sector}</table>
{recs_html_extra}

<h2>5. Recomendaciones para la zona</h2>
<ol>{lista_recs}</ol>

<h2>6. Lista priorizada para la medición de hemoglobina</h2>
<table><tr><th class="c nw">N.°</th><th>Código</th><th>Sector</th><th class="c">Edad (meses)</th><th>Sexo</th>
<th class="c">Altitud</th><th class="c">Riesgo</th><th class="c">Nivel</th><th class="c">Hierro</th><th class="c">CRED</th>
<th>Factores principales y observaciones</th></tr>{filas_ninos}</table>

<p class="nota">Modelo: {escape(nombre_modelo)} (AUC en prueba = {auc_txt}). El riesgo es una estimación para priorizar
la medición de hemoglobina; no es un diagnóstico. Riesgo bajo: menos de 40 %; medio: 40 % a 59 %; alto: 60 % o más.
Los niños se identifican solo con códigos para proteger su privacidad.</p>
</body></html>"""
