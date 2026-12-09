# Prototipo web de apoyo al tamizaje de anemia infantil

Prototipo académico del proyecto «Prototipo de aplicación web basado en Machine Learning para la predicción del riesgo de anemia infantil, 2026» (Universidad César Vallejo, Ingeniería de Sistemas).

- Datos: INEI, Encuesta Demográfica y de Salud Familiar (ENDES) 2024, niños de 6 a 35 meses (9986 registros).
- Modelo: bosque aleatorio (AUC en prueba = 0,66), comparado con regresión logística y potenciado de gradiente.
- La primera vez que se abre en un servidor, la app entrena el modelo con `datos/endes_2024_preparado.csv` (1 a 2 minutos).

**Herramienta de apoyo para priorizar la medición de hemoglobina. No reemplaza el examen ni el diagnóstico médico.**

Uso local:

```
pip install -r requirements.txt
python entrenar.py --datos datos/endes_2024_preparado.csv
python -m streamlit run app.py
```

Autor: Henry Frank Huaranga Jayo · Asesor: Mgtr. Néstor Giankeiler Burga Vásquez
