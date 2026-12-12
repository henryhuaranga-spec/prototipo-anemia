"""
Demo: herramienta de apoyo al tamizaje de anemia infantil (versión 5).

    python -m streamlit run app.py

Pestañas:
  1. Evaluar a un niño: riesgo, explicación, orientación y curva por edad.
  2. Lista priorizada: niños evaluados en la jornada, del mayor al menor riesgo.
  3. Informe de la jornada: al finalizar la jornada (cualquier número de niños) se emite el informe.
  4. Sobre el modelo: métricas y gráficos generados por entrenar.py.
"""
from datetime import date, datetime
from pathlib import Path
import subprocess
import sys

import altair as alt
import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from modelo import (ETIQUETA_FACTOR, factor_aplica, curva_edad, explicar, informe_html, nivel_riesgo,
                    orientaciones)

st.set_page_config(page_title="Tamizaje de anemia infantil", page_icon="🩸", layout="centered")
RESULTADOS = Path("resultados")
ETIQ_QUINTIL = {1: "1 · Muy bajo", 2: "2 · Bajo", 3: "3 · Medio", 4: "4 · Alto", 5: "5 · Muy alto"}
ETIQ_EDUC = ["Sin nivel", "Primaria", "Secundaria", "Superior"]

# Casos de ejemplo para la sustentación (un clic carga todos los datos)
EJEMPLOS = {
    "Bebé de la sierra rural": dict(edad=8, sexo="Hombre", area="Rural", altitud=3900, quintil=1, educ=1),
    "Niña de ciudad, costa": dict(edad=30, sexo="Mujer", area="Urbana", altitud=150, quintil=5, educ=3),
    "Niño urbano, Cusco": dict(edad=24, sexo="Hombre", area="Urbana", altitud=3400, quintil=4, educ=3),
    "Bebé de la selva": dict(edad=10, sexo="Hombre", area="Rural", altitud=150, quintil=2, educ=2),
}


def reentrenar_rapido():
    """Vuelve a ajustar solo el Random Forest (mismos parámetros y división que entrenar.py).

    Se usa cuando el modelo guardado no se puede abrir porque el servidor tiene otra
    versión de scikit-learn. Las tablas de «Sobre el modelo» no cambian.
    """
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from modelo import VARIABLES
    df = pd.read_csv(DATOS_ENDES)
    X, y = df[VARIABLES], df["anemia"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, class_weight="balanced",
                                random_state=42, n_jobs=1).fit(X_tr, y_tr)
    paquete = {"modelo": rf, "nombre": "Random Forest",
               "referencia": {v: float(X_tr[v].median()) for v in VARIABLES},
               "auc": float(roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1])), "sintetico": False}
    RESULTADOS.mkdir(exist_ok=True)
    joblib.dump(paquete, RESULTADOS / "modelo.joblib")
    return paquete


@st.cache_resource
def cargar():
    try:
        return joblib.load(RESULTADOS / "modelo.joblib")
    except Exception:
        # Modelo guardado con otra versión de scikit-learn: se reajusta una sola vez
        if not DATOS_ENDES.exists():
            raise
        with st.spinner("Actualizando el modelo para este servidor (solo una vez, menos de 1 minuto)…"):
            return reentrenar_rapido()


DATOS_ENDES = Path("datos") / "endes_2024_preparado.csv"
if not (RESULTADOS / "modelo.joblib").exists() and DATOS_ENDES.exists():
    # Primera vez en un servidor (por ejemplo, Streamlit Community Cloud): entrena con la ENDES 2024
    with st.spinner("Preparando el modelo con los datos de la ENDES 2024 (solo la primera vez, 1 a 2 minutos)…"):
        r = subprocess.run([sys.executable, "entrenar.py", "--datos", str(DATOS_ENDES)],
                           capture_output=True, text=True)
    if r.returncode == 0:
        st.rerun()
    st.error("No se pudo entrenar el modelo automáticamente.")
    st.code(r.stderr[-2000:] or r.stdout[-2000:])
    st.stop()

if not (RESULTADOS / "modelo.joblib").exists():
    st.error("No se encontró el modelo entrenado. Cierra la app (Ctrl + C) y ejecuta en la terminal:\n\n"
             "`python entrenar.py --datos datos/endes_2024_preparado.csv`\n\n"
             "Luego vuelve a abrirla con `python -m streamlit run app.py`.")
    st.stop()

paquete = cargar()
modelo, referencia = paquete["modelo"], paquete["referencia"]

# Estado inicial de los campos y de la lista
VALORES_INICIALES = dict(codigo="", sector="", edad=12, sexo="Hombre", area="Urbana",
                         altitud=150, quintil=3, educ=2, hierro="No sabe", cred="No sabe", obs="")
for k, v in VALORES_INICIALES.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("lista", [])
st.session_state.setdefault("jornada_ficticia", False)  # True si se cargó la jornada de ejemplo
st.session_state.setdefault("aviso", None)          # aviso al agregar (sin código / repetido)
st.session_state.setdefault("mensaje_lista", None)  # mensaje tras editar o eliminar
st.session_state.setdefault("ultimo", None)
st.session_state.setdefault("informe_guardado", None)   # ruta del archivo guardado
st.session_state.setdefault("informe_final", None)      # HTML del informe emitido
for k, v in dict(j_zona="", j_est="", j_resp="", j_fecha=date.today()).items():
    st.session_state.setdefault(k, v)


def datos_jornada() -> dict:
    s = st.session_state
    return {"zona": s.j_zona, "establecimiento": s.j_est, "responsable": s.j_resp,
            "fecha": s.j_fecha.strftime("%d/%m/%Y"), "cierre": datetime.now().strftime("%H:%M")}


def generar_informe() -> str:
    return informe_html(lista_df(), datos_jornada(),
                        paquete["nombre"], paquete["auc"],
                        bool(paquete.get("sintetico")),
                        ficticia=st.session_state["jornada_ficticia"])


def normalizar_codigo(codigo: str) -> str:
    """Quita espacios y pasa a mayúsculas para comparar códigos (hc-001 = HC-001)."""
    return (codigo or "").strip().upper()


def lista_df() -> pd.DataFrame:
    """La lista como tabla, sin las columnas internas (las que empiezan con _)."""
    df = pd.DataFrame(st.session_state["lista"])
    return df[[c for c in df.columns if not c.startswith("_")]]


def evaluar(d: dict) -> dict:
    """Calcula riesgo, nivel y factores de un niño y arma su fila para la lista."""
    caso = {"edad_meses": d["edad"], "sexo": 1 if d["sexo"] == "Hombre" else 2,
            "area": 1 if d["area"] == "Urbana" else 2, "altitud": d["altitud"],
            "quintil_riqueza": d["quintil"], "educacion_madre": d["educ"]}
    riesgo = float(modelo.predict_proba(pd.DataFrame([caso]))[0, 1])
    exp0 = explicar(modelo, caso, referencia)
    suben = [f.clave for f in exp0.itertuples() if f.aporte >= 0.03 and f.clave in ETIQUETA_FACTOR
             and factor_aplica(f.clave, caso)]
    fila = {"Código": normalizar_codigo(d["codigo"]) or "(sin código)", "Sector": d["sector"] or "(sin sector)",
            "Edad (meses)": d["edad"], "Sexo": d["sexo"], "Área": d["area"], "Altitud": d["altitud"],
            "Riesgo (%)": round(riesgo * 100), "Nivel": nivel_riesgo(riesgo)[0],
            "Suplemento de hierro": d["hierro"], "CRED al día": d["cred"],
            "Factores principales": "; ".join(ETIQUETA_FACTOR[k] for k in suben[:3]),
            "Observaciones": d["obs"], "Hora": datetime.now().strftime("%H:%M"),
            "Factores": ",".join(suben),
            "_datos": {k: d[k] for k in VALORES_INICIALES}}
    return {"caso": caso, "riesgo": riesgo, "fila": fila, "agregado": False,
            "hierro": d["hierro"], "cred": d["cred"]}


def cargar_jornada_ejemplo() -> None:
    """Llena la lista con 15 niños FICTICIOS para mostrar el informe en la presentación."""
    import random
    r = random.Random(2026)
    sectores = {"Sector Alto": (3850, 4100), "Sector Bajo": (3600, 3800), "Centro poblado": (3700, 3850)}
    s = st.session_state
    s.j_zona = s.j_zona or "Centro poblado de ejemplo (datos ficticios)"
    s.j_est = s.j_est or "Puesto de salud de ejemplo"
    s.j_resp = s.j_resp or "Equipo del TIF"
    s["lista"] = []
    for i in range(15):
        sector = r.choice(list(sectores))
        alto, rural = sectores[sector], sector != "Centro poblado"
        d = dict(codigo=f"HC-{101 + i:04d}", sector=sector, edad=r.randint(6, 35),
                 sexo=r.choice(["Hombre", "Mujer"]), area="Rural" if rural else "Urbana",
                 altitud=r.randrange(alto[0], alto[1], 50), quintil=r.choice([1, 1, 2, 2, 3, 4]),
                 educ=r.choice([0, 1, 1, 2, 2, 3]), hierro=r.choice(["Sí", "Sí", "No", "No sabe"]),
                 cred=r.choice(["Sí", "Sí", "No"]), obs=r.choice(["", "", "Madre solicita consejería",
                                                                  "Vivienda alejada", "Volver la próxima semana"]))
        s["lista"].append(evaluar(d)["fila"])
    s["jornada_ficticia"] = True
    s["ultimo"] = None
    s["informe_final"] = None
    s["informe_guardado"] = None


def cargar_ejemplo(nombre: str) -> None:
    for k, v in EJEMPLOS[nombre].items():
        st.session_state[k] = v
    st.session_state["codigo"] = ""   # el código lo escribe el usuario
    st.session_state["ultimo"] = None


def informe_desactualizado() -> None:
    st.session_state["informe_final"] = None
    st.session_state["informe_guardado"] = None


def agregar_a_lista(reemplazar: bool = False) -> None:
    """Agrega el niño evaluado. No permite códigos vacíos ni repetidos,
    salvo que el usuario elija reemplazar el registro anterior."""
    u = st.session_state["ultimo"]
    st.session_state["aviso"] = None
    if not u or u.get("agregado"):
        return
    codigo = u["fila"]["Código"]
    if codigo == "(sin código)":
        st.session_state["aviso"] = ("sin_codigo", "")
        return
    lista = st.session_state["lista"]
    repetido = [i for i, f in enumerate(lista) if f["Código"] == codigo]
    if repetido and not reemplazar:
        st.session_state["aviso"] = ("repetido", codigo)
        return
    for i in reversed(repetido):
        lista.pop(i)
    lista.append(u["fila"])
    u["agregado"] = True
    informe_desactualizado()


def eliminar_de_lista(codigo: str) -> None:
    st.session_state["lista"] = [f for f in st.session_state["lista"] if f["Código"] != codigo]
    st.session_state["mensaje_lista"] = f"Se eliminó a {codigo} de la lista."
    informe_desactualizado()


def editar_de_lista(codigo: str) -> None:
    """Devuelve los datos del niño al formulario y lo saca de la lista.
    Después de corregir, se vuelve a estimar el riesgo y a agregar."""
    fila = next(f for f in st.session_state["lista"] if f["Código"] == codigo)
    for k, v in fila["_datos"].items():
        st.session_state[k] = v
    st.session_state["codigo"] = codigo
    st.session_state["lista"] = [f for f in st.session_state["lista"] if f["Código"] != codigo]
    st.session_state["ultimo"] = None
    st.session_state["mensaje_lista"] = (f"Los datos de {codigo} están en la pestaña «Evaluar a un niño». "
                                         "Corrígelos, pulsa «Estimar riesgo» y luego «Agregar a la lista».")
    informe_desactualizado()


def finalizar_jornada() -> None:
    """Emite el informe con todos los niños evaluados y guarda una copia en informes/."""
    html_inf = generar_informe()
    carpeta = Path("informes")
    carpeta.mkdir(exist_ok=True)
    zona = "".join(ch if ch.isalnum() else "_" for ch in (st.session_state.j_zona or "zona"))
    ruta = carpeta / f"informe_{zona}_{st.session_state.j_fecha:%Y%m%d}_{datetime.now():%H%M}.html"
    ruta.write_text(html_inf, encoding="utf-8")
    st.session_state["informe_final"] = html_inf
    st.session_state["informe_guardado"] = str(ruta.resolve())


def nueva_jornada() -> None:
    for k in ["lista"]:
        st.session_state[k] = []
    st.session_state["jornada_ficticia"] = False
    for k in ["ultimo", "informe_final", "informe_guardado", "aviso"]:
        st.session_state[k] = None
    st.session_state["codigo"] = ""


# ---------------------------------------------------------------- encabezado
st.title("Apoyo al tamizaje de anemia infantil")
auc_txt = f"{paquete['auc']:.2f}".replace(".", ",")
st.caption(f"Modelo: {paquete['nombre']} · AUC en prueba: {auc_txt} · "
           "Prototipo académico. No reemplaza la medición de hemoglobina ni el diagnóstico médico.")
if paquete.get("sintetico"):
    st.warning("Modelo entrenado con datos SIMULADOS. Vuelve a entrenar con la ENDES antes de la sustentación.")

n_lista = len(st.session_state["lista"])
if st.session_state["informe_final"]:
    st.success(f"Jornada finalizada: informe emitido con {n_lista} niños de "
               f"{st.session_state.j_zona or 'la zona'} (pestaña «Informe de la jornada»).")

if st.session_state["mensaje_lista"]:
    st.success(st.session_state["mensaje_lista"])
    st.session_state["mensaje_lista"] = None

tab_eval, tab_lista, tab_inf, tab_modelo = st.tabs(
    ["Evaluar a un niño", f"Lista priorizada ({n_lista})", "Informe de la jornada", "Sobre el modelo"])

# ---------------------------------------------------------------- pestaña 1
with tab_eval:
    st.markdown("**Casos de ejemplo**")
    cols = st.columns(len(EJEMPLOS))
    for col, nombre in zip(cols, EJEMPLOS):
        col.button(nombre, on_click=cargar_ejemplo, args=(nombre,), width="stretch")

    with st.form("datos"):
        st.caption("Identifica al niño solo con el código del establecimiento. No escribas nombres.")
        c1, c2 = st.columns(2)
        c1.text_input("N.° de historia clínica o código del padrón", key="codigo", placeholder="Ej.: HC-0123")
        c2.text_input("Sector o caserío", key="sector", placeholder="Ej.: Sector Alto")
        c1.slider("Edad del niño (meses)", 6, 35, key="edad")
        c2.radio("Sexo", ["Hombre", "Mujer"], horizontal=True, key="sexo")
        c1.radio("Área de residencia", ["Urbana", "Rural"], horizontal=True, key="area")
        c2.number_input("Altitud del lugar (msnm)", 0, 5000, step=50, key="altitud")
        c1.select_slider("Nivel económico del hogar", options=[1, 2, 3, 4, 5],
                         format_func=lambda q: ETIQ_QUINTIL[q], key="quintil")
        c2.selectbox("Educación de la madre", [0, 1, 2, 3],
                     format_func=lambda e: ETIQ_EDUC[e], key="educ")
        st.markdown("**Seguimiento**")
        c3, c4 = st.columns(2)
        c3.radio("¿Recibe suplemento de hierro?", ["Sí", "No", "No sabe"], horizontal=True, key="hierro")
        c4.radio("¿Tiene su control CRED al día?", ["Sí", "No", "No sabe"], horizontal=True, key="cred")
        st.text_input("Observaciones (opcional, sin datos personales)", key="obs")
        enviar = st.form_submit_button("Estimar riesgo", type="primary")

    if enviar:
        st.session_state["aviso"] = None
        st.session_state["ultimo"] = evaluar({k: st.session_state[k] for k in VALORES_INICIALES})

    u = st.session_state["ultimo"]
    if u:
        caso, riesgo = u["caso"], u["riesgo"]
        nivel, color, accion = nivel_riesgo(riesgo)

        st.divider()
        m1, m2 = st.columns([2, 1])
        m1.subheader(f"Riesgo estimado: :{color}[{nivel}] ({riesgo:.0%})")
        m2.button("Agregar a la lista", on_click=agregar_a_lista,
                  disabled=u["agregado"], width="stretch")
        aviso = st.session_state["aviso"]
        if aviso and not u["agregado"]:
            if aviso[0] == "sin_codigo":
                st.warning("Escribe el código del niño (por ejemplo HC-0001) y vuelve a pulsar «Estimar riesgo» "
                           "antes de agregarlo a la lista.")
            else:
                st.warning(f"El código **{aviso[1]}** ya está en la lista. Si es otro niño, cambia el código y vuelve "
                           "a estimar el riesgo. Si es el mismo niño y quieres corregir sus datos, reemplaza el registro.")
                st.button(f"Reemplazar el registro de {aviso[1]}", on_click=agregar_a_lista,
                          kwargs={"reemplazar": True})
        st.progress(riesgo)
        st.info(f"**Acción sugerida:** {accion}")

        # Explicación con colores: rojo sube el riesgo, verde lo baja
        exp = explicar(modelo, caso, referencia)
        exp["puntos"] = (exp["aporte"] * 100).round(1)
        exp["color"] = exp["puntos"].map(lambda p: "#d1495b" if p > 0 else "#2a9d8f")
        tipico = (f"{referencia['edad_meses']:.0f} meses, "
                  f"nivel económico {ETIQ_QUINTIL[round(referencia['quintil_riqueza'])][4:].lower()}, "
                  f"madre con {ETIQ_EDUC[round(referencia['educacion_madre'])].lower()}")
        st.markdown(f"**¿Por qué este resultado?** Comparación con un niño típico de los datos ({tipico}).")
        orden = exp["variable"].tolist()
        grafico = alt.Chart(exp).mark_bar().encode(
            x=alt.X("puntos:Q", title="Puntos de riesgo (rojo sube, verde baja)"),
            y=alt.Y("variable:N", sort=orden, title=None),
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[alt.Tooltip("variable:N", title="Factor"),
                     alt.Tooltip("puntos:Q", title="Puntos")],
        ).properties(height=220)
        st.altair_chart(grafico)

        msgs = orientaciones(exp, caso=u["caso"])
        if u.get("hierro") == "No":
            msgs.insert(0, "No recibe suplemento de hierro: coordinar su entrega según la norma técnica "
                           "vigente del MINSA.")
        if u.get("cred") == "No":
            msgs.insert(0, "Control CRED pendiente: programar la cita.")
        if msgs:
            st.markdown("**Orientación para la consejería**")
            for m in msgs:
                st.markdown(f"- {m}")

        # Curva: ¿cómo cambia el riesgo de este niño con la edad?
        st.markdown("**¿Cómo cambiaría su riesgo con la edad?** (los demás datos iguales)")
        curva = curva_edad(modelo, caso)
        actual = curva[curva["Edad (meses)"] == caso["edad_meses"]]
        zonas = pd.DataFrame({"y": [40, 60]})
        linea = alt.Chart(curva).mark_line(strokeWidth=3).encode(
            x=alt.X("Edad (meses):Q", scale=alt.Scale(domain=[6, 35])),
            y=alt.Y("Riesgo (%):Q", scale=alt.Scale(domain=[0, 100])))
        punto = alt.Chart(actual).mark_point(size=140, filled=True, color="#d1495b").encode(
            x="Edad (meses):Q", y="Riesgo (%):Q")
        umbrales = alt.Chart(zonas).mark_rule(strokeDash=[4, 4], color="grey").encode(y="y:Q")
        st.altair_chart((umbrales + linea + punto).properties(height=260))
        st.caption("Líneas punteadas: límites entre riesgo bajo (< 40 %), medio y alto (≥ 60 %). "
                   "El punto rojo es la edad actual.")

# ---------------------------------------------------------------- pestaña 2
with tab_lista:
    lista = st.session_state["lista"]
    if not lista:
        st.info("Aún no hay niños en la lista. Evalúa a un niño y pulsa «Agregar a la lista».")
    else:
        df = lista_df().sort_values("Riesgo (%)", ascending=False).reset_index(drop=True)
        df.index = df.index + 1
        a, b, c = st.columns(3)
        a.metric("Niños evaluados", len(df))
        b.metric("Riesgo alto", int((df["Nivel"] == "ALTO").sum()))
        c.metric("Riesgo alto sin hierro",
                 int(((df["Nivel"] == "ALTO") & (df.get("Suplemento de hierro", "") == "No")).sum()))
        if st.session_state["jornada_ficticia"]:
            st.warning("Esta lista incluye los 15 niños FICTICIOS de la jornada de ejemplo. "
                       "Para una jornada real, pulsa «Vaciar lista» y evalúa a los niños de la zona.")
        st.markdown("Orden sugerido para medir la hemoglobina, del mayor al menor riesgo:")
        df = df.drop(columns=["Factores"])
        st.dataframe(df)
        st.download_button("Descargar lista (CSV)", df.to_csv(index_label="Prioridad").encode("utf-8-sig"),
                           file_name="lista_priorizada.csv", mime="text/csv")

        st.markdown("**Corregir la lista**")
        opciones = list(df["Código"])
        elegido = st.selectbox(
            "Elige al niño", opciones,
            format_func=lambda c: (lambda r: f"{c} · {r['Sector']} · {r['Edad (meses)']} meses · "
                                             f"{r['Riesgo (%)']} % {r['Nivel']}")(df[df['Código'] == c].iloc[0]))
        e1, e2 = st.columns(2)
        e1.button("Editar datos", on_click=editar_de_lista, args=(elegido,), width="stretch",
                  help="Devuelve sus datos al formulario para corregirlos.")
        e2.button("Eliminar de la lista", on_click=eliminar_de_lista, args=(elegido,), width="stretch")
        st.divider()
        st.button("Vaciar lista", on_click=nueva_jornada)

# ---------------------------------------------------------------- pestaña 3
with tab_inf:
    st.markdown("**Datos de la jornada** (complétalos antes de empezar a evaluar)")
    a, b = st.columns(2)
    # Si se cambia algún dato de la jornada, el informe emitido queda desactualizado
    a.text_input("Zona o comunidad", key="j_zona", placeholder="Ej.: Comunidad de Chucuito",
                 on_change=informe_desactualizado)
    b.text_input("Establecimiento de salud", key="j_est", placeholder="Ej.: Puesto de salud X",
                 on_change=informe_desactualizado)
    a.text_input("Responsable", key="j_resp", on_change=informe_desactualizado)
    b.date_input("Fecha", key="j_fecha", format="DD/MM/YYYY", on_change=informe_desactualizado)

    n = len(st.session_state["lista"])
    st.metric("Niños evaluados en esta jornada", n)

    if st.session_state["informe_final"] is None:
        if n == 0:
            st.info("Evalúa a los niños de la zona y agrégalos a la lista. No hay un número fijo: "
                    "cuando termines, pulsa «Finalizar jornada y emitir informe».")
        else:
            st.info(f"Llevas {n} {'niño' if n == 1 else 'niños'}. Cuando termines de evaluar a todos los "
                    "niños de la zona, finaliza la jornada para emitir el informe.")
        c1, c2 = st.columns(2)
        c1.button("Finalizar jornada y emitir informe", type="primary", on_click=finalizar_jornada,
                  disabled=n == 0, width="stretch")
        c2.button("Cargar jornada de ejemplo (15 niños ficticios)", on_click=cargar_jornada_ejemplo,
                  width="stretch", help="Para la presentación: reemplaza la lista actual por datos ficticios.")
    else:
        st.success(f"Informe emitido con {n} {'niño' if n == 1 else 'niños'}.")
        st.caption(f"Copia guardada en: {st.session_state['informe_guardado']}")
        c1, c2 = st.columns(2)
        c1.download_button("Descargar informe (imprimir como PDF)",
                           st.session_state["informe_final"].encode("utf-8"), type="primary",
                           file_name=Path(st.session_state["informe_guardado"]).name, mime="text/html")
        c2.button("Iniciar nueva jornada", on_click=nueva_jornada,
                  help="Vacía la lista para evaluar otra zona. El informe ya quedó guardado.")
        st.button("Volver a emitir el informe", on_click=finalizar_jornada,
                  help="Genera el informe otra vez con la lista y los datos de la jornada actuales.")
        st.caption("Si cambias los datos de la jornada o agregas, editas o eliminas un niño, el informe "
                   "se marca como desactualizado y puedes emitirlo de nuevo.")
        with st.expander("Vista previa del informe", expanded=True):
            components.html(st.session_state["informe_final"], height=900, scrolling=True)

# ---------------------------------------------------------------- pestaña 4
with tab_modelo:
    st.markdown("Resultados generados por `entrenar.py` sobre el conjunto de prueba "
                "(datos que el modelo no vio al entrenar).")
    archivos = {
        "Comparación de los tres modelos (objetivo específico 1)": "comparacion_modelos.csv",
        "Importancia de las variables en el mejor modelo (objetivo específico 2)": "importancia_variables.csv",
        "Desempeño por área de residencia (equidad)": "equidad_por_area.csv",
    }
    for titulo, archivo in archivos.items():
        ruta = RESULTADOS / archivo
        if ruta.exists():
            st.markdown(f"**{titulo}**")
            st.dataframe(pd.read_csv(ruta), hide_index=True)
    if (RESULTADOS / "curvas_roc.png").exists():
        st.markdown("**Curvas ROC**")
        st.image(str(RESULTADOS / "curvas_roc.png"))
    st.caption("AUC: capacidad de distinguir niños con y sin anemia (0,5 = azar; 1 = perfecto). "
               "Sensibilidad: proporción de niños con anemia que el modelo detecta.")
