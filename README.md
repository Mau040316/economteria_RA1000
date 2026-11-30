[README.md](https://github.com/user-attachments/files/35648314/README.md)
# ¿Cuánto vale una casa en San Diego?

Proyecto final de Econometría (Universidad Panamericana, noviembre 2026). Equipo 5: Santiago y Mauricio.

## Objetivo
Estimar con una regresión el precio de venta de casas unifamiliares en el condado de San Diego, para calcular el **ARV** (valor de venta de una casa remodelada) y decidir cuánto pagar al hacer flipping. La regla del negocio es comprar a 75–80 % del ARV.

## Datos
- **Fuente pública:** Redfin, sección *Sold* de cada código postal (CSV).
- **Muestra:** 759 casas unifamiliares vendidas entre el 26-may y el 17-nov de 2026, en 13 códigos postales (La Mesa, Del Mar, El Cajón, Encinitas, Escondido, La Jolla, Poway, Ramona, Rancho Santa Fe, San Marcos, Kensington, UTC y Rancho Bernardo).
- **Limpieza:** sin duplicados, condominios ni valores extremos (precio entre $250 mil y $5 millones). El detalle de filas quitadas está en `salida/datos_log.json`.

## Método
Regresión por MCO en logaritmos: `ln(precio) = zona + tamaño + recámaras + baños + terreno + antigüedad + mes de venta + error`. Se compararon cuatro modelos (A, A2, B, C) y se eligió el B. Se probaron hipótesis con la prueba F, se revisó multicolinealidad (VIF y correlaciones) y los supuestos, y se validó con validación cruzada de 10 pliegues.

## Resultados
| Tema | Resultado |
|---|---|
| Ajuste | R² = 0.877 con zona; 0.464 sin zona |
| Tamaño | +10 % de tamaño → +5.7 % de precio |
| Baños | +1 baño → +6.5 % |
| Tendencia | −1.2 % por mes en el periodo |
| H1: ¿el tamaño pesa igual en todas las zonas? | No: F = 10.12, p < 0.001 (elasticidad 0.54 zonas bajas, 0.66 medias, 0.45 altas) |
| H2: ¿importa la zona? | Sí: F = 186, p < 0.001 |
| Multicolinealidad | VIF máximo 4.7 (umbral 10); correlación tamaño–baños 0.83 |
| Supuestos | Hay heterocedasticidad y correlación espacial: se usan errores robustos (HC1) y por celda geográfica |
| Validación | Error mediano de 11 %; 46 % de las casas dentro de ±10 % |
| Prueba con casas vendidas del negocio | El modelo quedó entre −12 % y +10 % del precio real |

**Uso en el negocio:** ARV conservador = ARV del modelo × 0.88; compra máxima = 75–80 % de ese valor.

## Limitaciones y siguiente paso
Solo 5.7 meses de datos y solo casas unifamiliares. El modelo no ve la **condición de la casa** (remodelada o por remodelar), que es parte del error. Agregar una variable de condición permitiría medir cuánto sube el precio al remodelar y compararlo con el costo de rehab.

## Cómo reproducir
- **Colab:** abrir `Correr_en_Colab.ipynb` y seguir las celdas.
- **Local:** `pip install -r requirements.txt` y luego `bash run_all.sh`. Genera las tablas, las figuras y el informe PDF en `salida/`.

## Archivos
- `Informe_Econometria_Equipo5.pdf`: reporte completo.
- `Presentacion_Equipo5.pptx`: presentación.
- `preparar_datos.py`, `modelo.py`, `analisis_publico.py`: limpieza, modelo y análisis.
- `datos/redfin/`: CSV originales de Redfin.
