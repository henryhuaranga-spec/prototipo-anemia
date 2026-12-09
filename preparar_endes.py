"""
Paso 1: unir los módulos de la ENDES en una sola tabla lista para entrenar.

Descarga los módulos de la ENDES (año que elijas) desde el portal de
microdatos del INEI: https://proyectos.inei.gob.pe/microdatos/
  - RECH0  (hogar: área, altitud)
  - RECH23 (hogar: índice de riqueza)
  - RECH6  (niños: edad, sexo, hemoglobina, nivel de anemia, educación de la madre)

Guárdalos como CSV en la carpeta datos/ y ejecuta:
    python preparar_endes.py --anio 2024

IMPORTANTE: los códigos de variables de abajo son los habituales de la ENDES,
pero verifícalos en el diccionario de datos del año que descargues.
"""
import argparse
from pathlib import Path

import pandas as pd

# Columna estándar  ->  (módulo, código ENDES)
MAPEO = {
    "edad_meses":      ("RECH6", "HC1"),    # edad del niño en meses
    "sexo":            ("RECH6", "HC27"),   # 1 = hombre, 2 = mujer
    "nivel_anemia":    ("RECH6", "HC57A"),  # anemia según OMS 2024 / RM 251-2024-MINSA
    "educacion_madre": ("RECH6", "HC61"),   # 0 sin nivel, 1 primaria, 2 secundaria, 3 superior
    "area":            ("RECH0", "HV025"),  # 1 urbana, 2 rural
    "altitud":         ("RECH0", "HV040"),  # metros sobre el nivel del mar
    "quintil_riqueza": ("RECH23", "HV270"), # 1 más pobre ... 5 más rico
}
LLAVE_HOGAR = "HHID"


def leer(carpeta: Path, modulo: str) -> pd.DataFrame:
    df = pd.read_csv(carpeta / f"{modulo}.csv", encoding="latin-1", low_memory=False)
    df.columns = [c.upper().strip() for c in df.columns]
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--carpeta", default="datos")
    p.add_argument("--anio", required=True)
    args = p.parse_args()
    carpeta = Path(args.carpeta)

    ninos = leer(carpeta, "RECH6")
    hogar = leer(carpeta, "RECH0")
    riqueza = leer(carpeta, "RECH23")

    cols = lambda mod: [c for (m, c) in MAPEO.values() if m == mod]
    df = (ninos[[LLAVE_HOGAR] + cols("RECH6")]
          .merge(hogar[[LLAVE_HOGAR] + cols("RECH0")], on=LLAVE_HOGAR, how="left")
          .merge(riqueza[[LLAVE_HOGAR] + cols("RECH23")], on=LLAVE_HOGAR, how="left"))
    df = df.rename(columns={c: k for k, (_, c) in MAPEO.items()})
    for c in MAPEO:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Criterios de inclusión: 6 a 35 meses, con nivel de anemia medido
    df = df[df["edad_meses"].between(6, 35)]
    df = df[df["nivel_anemia"].isin([1, 2, 3, 4])]
    df["anemia"] = (df["nivel_anemia"] < 4).astype(int)  # 1 = tiene anemia
    df = df.drop(columns=["nivel_anemia", LLAVE_HOGAR]).dropna()

    salida = carpeta / f"endes_{args.anio}_preparado.csv"
    df.to_csv(salida, index=False)
    print(f"{len(df)} niños guardados en {salida}")
    print(f"Prevalencia de anemia en la muestra: {df['anemia'].mean():.1%}")


if __name__ == "__main__":
    main()
