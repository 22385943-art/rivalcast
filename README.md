# rivalcast

Coge una pelea real y devuelve el mismo vídeo con la probabilidad, fotograma a fotograma, de cada técnica que puede lanzar un peleador en el próximo segundo.
Sin etiquetar nada a mano, en local y gratis. (Nombre provisional.)

## Instalar

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

Hace falta `ffmpeg` en el PATH. El detector de pose ya viene en `models/`, no descarga nada.

## Conseguir peleas reales gratis

```
python -m rivalcast fetch             # lista
python -m rivalcast fetch mma-2012-4  # 4 finales de MMA del ejército de EE. UU.
```

Son 11 vídeos y unas 11 horas de MMA y boxeo, de dominio público (DVIDS), en la versión web de unos 720x406. En boxeo varios púgiles repiten.
No incluyen a nadie de la UFC: los vídeos de la UFC tienen dueño y no se descargan desde aquí.
La descarga se ha comprobado hasta encontrar cada archivo, todavía no con un vídeo entero.

## Analizar a un peleador

```
# 1. Leer sus peleas (una vez cada una). --rounds deja fuera entradas, descansos y repeticiones
python -m rivalcast read pelea.mp4 --left gaethje --right rival --order 20250308 --rounds 10:00-15:00,16:00-21:00,22:00-27:00

# 2. Aprender de todas las leídas. Al final imprime la nota en asaltos que no había visto
python -m rivalcast train tapes

# 3. Qué hace, técnica a técnica, y sus hábitos
python -m rivalcast report tapes --fighter gaethje

# 4. El vídeo
python -m rivalcast video pelea.mp4 --tape tapes/20250308_pelea.npz --tapes tapes --fighter gaethje --start 5:00 --end 10:00
```

- `--left` es quien está a la izquierda al empezar el primer asalto leído. Después los sigue por su aspecto, también tras un corte de plano.
- `--order` es la fecha. El modelo nunca aprende de nada posterior al momento que está mostrando.
- `--start` y `--end` cuentan tiempo de pelea leído, sin descansos.
- `--quality full` lee más rápido y con algo menos de precisión.

## Punto de partida con estadística real

```
git clone https://github.com/Greco1899/scrape_ufc_stats
python -m rivalcast style scrape_ufc_stats                             # nota en combates no vistos
python -m rivalcast style scrape_ufc_stats --fighter "Justin Gaethje"  # ritmo previsto y similares
```

Dice con qué frecuencia lanza cada cosa un peleador y quién pelea como él. No dice cuándo: eso sale del vídeo.
Todavía no está conectado al modelo de vídeo. Los datos no se incluyen aquí (GPL-3.0).

## Baloncesto real

```
git clone https://github.com/open-starlab/TrackID3x3
python -m rivalcast court TrackID3x3                       # examen en partidos no vistos
python -m rivalcast court TrackID3x3 --out baloncesto.mp4  # el vídeo, sobre el clip real
python -m rivalcast court TrackID3x3 --check               # error de la lectura del vídeo
```

Para cada jugador, qué hará en el próximo segundo: quedarse, atacar el aro, abrirse, irse a su izquierda o a su derecha.
Las cinco suman 100%. Aprende de posiciones reales de baloncesto 3x3; los partidos de los dos clips quedan fuera del entrenamiento.

Examen en 5 partidos posteriores a los usados para aprender (43 posesiones, 45.246 momentos, tomados cada 0,2 s):

| Pronóstico | Aciertos | Dirección al arrancar desde parado (n = 1.960) |
|---|---|---|
| La costumbre del jugador | 42% | 48% |
| Que siga la inercia que lleva | 56% | 48% |
| **Modelo** | **62%** | **57%** |

Su error (pérdida logarítmica) es un 33,7% menor que el de la costumbre (32,5 a 34,8) y un 14,9% menor que el de la inercia (13,9 a 15,9).

**Lectura del vídeo** (`team.py`). Encuentra la pista por el color del suelo, a los jugadores, los dos equipos por la camiseta y el balón.
Comparada con las posiciones medidas, que no ve:

| | Clip limpio (3,3 s) | Clip difícil (5,5 s) |
|---|---|---|
| Error mediano | 17 cm | 28 cm |
| A menos de 1 m del jugador correcto | 100% | 80% |
| Aciertos con lo que lee | 79% | 57% |
| Aciertos con las posiciones medidas | 78% | 62% |
| Aciertos diciendo siempre "se queda" | 53% | 49% |

En el difícil se juntan tres jugadores bajo el aro y dos paneles del clip original tapan parte de la pista. **La lectura se ha ajustado mirando estos dos clips**: falta medirla en otros.

- Supone cámara fija, media pista 3x3 entera en la imagen, suelo de un color distinto al de alrededor y la canasta al fondo.
- En las manos el balón casi no se ve: se da por hecho que sigue siendo del último que lo tocó.
- Aún no predice tiro, pase ni bote: los partidos con los que aprende no traen el balón.
- Corregir por jugador apenas aporta aquí, y tomar prestado de sus similares, nada: son 9 dorsales y todos parecidos.

## Otras disciplinas y otros deportes

- **Contacto.** `read --discipline boxing` (o `kickboxing`, `muaythai`, `taekwondo`, `mma`). Todas comparten catálogo y modelo: lo aprendido en boxeo sirve para las manos en MMA.
- **Cualquier duelo de uno contra uno.** `train --auto` descubre los movimientos solo, sin catálogo, y los describe por lo que hace el cuerpo ("La pierna trasera alta y adelante").
- **Deportes con balón o de equipo.** Hay una primera versión de baloncesto (arriba). Lee a los seis jugadores y el balón; otros formatos aún no se han probado.

Para dar nombres propios a un deporte se crea un `Sport` (`schema.py`) con sus acciones y su detector. El modelo no se toca.

## Técnicas de contacto

Jab y directo (cabeza, cuerpo) · gancho (mano delantera o trasera; cabeza, cuerpo) · overhand · uppercut (delantera, trasera) ·
patada delantera o trasera: calf kick, low kick, al cuerpo, a la cabeza, frontal · patada giratoria · rodilla (delantera, trasera) · entrada a las piernas.

Se añaden en `schema.py` (catálogo) y `kinematics.py` (`detect`).

## Cómo funciona

1. **Quién es quién.** Antes de empezar mira 48 fotogramas repartidos por la pelea y aprende cómo van vestidos, guantes incluidos, los dos peleadores y el árbitro. Dos personas de un mismo fotograma nunca se toman por la misma. Si solo ve a un peleador, busca al otro a su lado, a su mismo tamaño. MoveNet los localiza y BlazePose saca su pose 3D.
2. **Ángulo de cámara.** Todo se mide en el eje entre los dos peleadores, no en el de la imagen.
3. **Técnicas** detectadas por la trayectoria 3D de manos, pies y cadera. La altura de una patada se compara con las rodillas, la cadera y el cuello del rival.
4. **El futuro es la etiqueta.** El modelo ve solo el pasado y aprende qué empieza entre 0,2 y 1,2 s después.
5. **Él frente a similares.** Parte de quienes pelean como él y su propio tape lo corrige según la evidencia. El reparto se ajusta solo.
6. **Variante.** Dentro de cada familia, vota cada técnica pasada según lo parecida que fue la situación.

## Límites conocidos

- Las precisiones medidas son sobre peleas sintéticas (`selftest`) . La predicción técnica a técnica de `train` y `video` solo se ha medido en peleas sintéticas. La de puño o patada, en peleas reales (abajo). **Falta medirlo con peleas de la UFC.**

### Anticipar puños y patadas en peleas profesionales reales

```
git clone https://github.com/sswhitehat/StrikeMetrics---Kickboxing-AI-Tool StrikeMetrics
python -m rivalcast strikes StrikeMetrics
```

Aprende de cinco combates de kickboxing y muay thai de ONE y Glory, ya convertidos en puntos del cuerpo (`skeletons.py`, `strikes.py`).
Para cada peleador dice si en el próximo segundo llega un puño, una patada o nada. Se le pregunta entre 0,3 y 1,3 segundos antes del impacto.
Un detector aprendido en los combates anotados a mano busca los golpes en los otros tres.

| Combate no estudiado | Golpes | Error frente a decir siempre la media | Error frente a mirar solo la distancia | Orden |
|---|---|---|---|---|
| Anotado a mano, largo | 206 | 7,5% menor (5,0 a 9,7) | 6,7% menor (4,3 a 8,9) | 67% |
| Anotado a mano, corto | 59 | 1,2% menor (-3,1 a 5,5) | 0,5% mayor (4,9 mayor a 4,2 menor) | 58% |

"Orden" es la frecuencia con que da más probabilidad a un momento con golpe que a uno sin él; el azar es 50%.
Los ajustes se eligieron en los otros tres combates, con golpes encontrados por el detector.

- En el combate corto no se puede afirmar que mejore: el intervalo incluye el cero.
- Se queda corto: en el largo, cuando dice 16% pasa el 34% de las veces. El detector se pierde cerca de la mitad de los golpes.
- Corregir con el ritmo del propio combate dobla la mejora en el largo (de 3,5% a 7,5%).
- Sin imagen no se sabe quién es quién tras un corte de plano: no hay hábitos por peleador.
- La pareja de peleadores se elige mirando el combate entero; acierta 164 de los 182 peleadores anotados. Los porcentajes solo miran el pasado.

### Lectura de combate real

Medida a mano en fotogramas de un vídeo de kickboxing (AAVISIE, «EK Kickboksen in de IISPA», 2023, CC BY 3.0, vía Wikimedia Commons), a unos 6 por segundo.
Cuenta como acierto situar a la peleadora correcta a menos de 35 píxeles, en una imagen de 640 de ancho. No mide la precisión de brazos y piernas.

| | Lector anterior | Lector actual |
|---|---|---|
| Fotogramas usados para ajustarlo (n = 74) | 55 bien, 14 a otra persona | 68 bien, 0 a otra persona |
| Mismo combate, momento no visto al ajustar (n = 28) | 14 bien, 14 al árbitro | 27 bien, 0 a otra persona |
| Otro combate, las dos en la esquina tras el poste (n = 15) | 3 bien, 10 a otra persona | 1 bien, 11 a otra persona |

- En la esquina falla: con las dos medio tapadas elige a gente del público.
- `raised_leg` reconoce patadas y rodillas en un solo fotograma. Marcó 6 veces una pierna en alto en 49 fotogramas y las 6 lo eran; se le escapan algunas.

- Suelo, clinch y pelea contra la valla: se leen mal o no se leen. Esos planos no cuentan para aprender.
- Con la cámara casi alineada con los dos (uno tapa al otro) baja la precisión.
- No distingue si el golpe entra ni si es una finta.
- Pocas peleas dan porcentajes cercanos a su media. Es lo correcto: no hay evidencia para más.

Usa vídeo sobre el que tengáis derechos.
