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
python -m rivalcast fetch boxeo-2011-141
```

Son 9 programas, unas 8 horas y media de MMA y boxeo, y 30 minutos de taekwondo en tres vídeos. Todo de dominio público (DVIDS), en la versión web. En boxeo varios púgiles repiten de un año a otro.
No incluyen a nadie de la UFC: los vídeos de la UFC tienen dueño y no se descargan desde aquí. Los doce se han descargado enteros.

## Boxeo real: qué mano va a salir

```
python -m rivalcast watch videos/20120430_boxeo-2012-132.mp4   # encuentra los asaltos y sigue a los dos (tarda más de lo que dura)
python -m rivalcast punches rounds                             # aprende de lo anterior a abril de 2012 y se examina con lo posterior
python -m rivalcast punches rounds --video videos/20120430_boxeo-2012-132.mp4 --bout 20120430_boxeo-2012-132_2 --round 1 --start 44:10 --end 45:00
```

`watch` no pide nada: localiza los asaltos, separa los combates, distingue al árbitro porque no lleva las manos en guardia y aprende cómo viste cada uno.
Para otros vídeos, los nombres van en `rounds/names.json`: `{"vídeo_combate": ["uno", "otro"]}`. Los de DVIDS ya vienen, sacados de los rótulos.

Para cada boxeador, la probabilidad de que lance la mano adelantada o la atrasada entre 0,2 y 1,2 segundos después. Nadie ha etiquetado nada:
un golpe es una mano que sale hacia el rival y vuelve, y el modelo aprende qué había justo antes.

**Examen.** Aprende de 10 combates (abril de 2011 a marzo de 2012) y se examina con los 3 de abril de 2012: 299 golpes, 10.132 momentos.

| | Error frente a decir siempre la media | Orden |
|---|---|---|
| Mirar solo la distancia | 2,2% menor | |
| Lo que haría cualquiera en esa situación | 5,7% menor (4,2 a 7,2) | 68% |
| **+ lo que lleva hecho en este combate** | **6,5% menor (4,8 a 8,2)** | **69%** |
| + sus combates anteriores | 5,9% menor (4,4 a 7,6) | 68% |

"Orden" es la frecuencia con que da más probabilidad a un momento con golpe que a uno sin él; el azar es 50%.

- Los porcentajes se cumplen: cuando dice entre 5% y 10%, pasa el 8% de las veces (n = 3.390); entre 20% y 30%, el 28% (n = 703).
- Qué mano: acierta el 63% cuando hay golpe. Decir siempre la adelantada acierta el 60%.
- **Los combates de meses o un año antes no ayudaron.** Tampoco en validación, y por eso están apagados. Son pocos: 15 boxeadores, y 7 repiten.

**¿Encuentra los golpes de verdad?**

- *Los jueces.* En los cuatro combates de 2011 el marcador sube con cada golpe puntuado. Entre 1 y 2,5 segundos antes de un punto, el programa ve golpear a su autor
  2,8 veces más de lo normal en él (68 puntos). Caza unos 0,4 golpes por punto: se le escapan muchos. Los umbrales se eligieron con esos mismos puntos.
- *A ojo*, en dos asaltos de 2012 no usados para ajustarlo: 33 de 48 detecciones son golpes claros. El resto son tanteos, manos en guardia o, una vez, el brazo del árbitro.

Límites:

- Los porcentajes hablan de los golpes que el programa detecta, no de todos. Los lanzados desde muy abajo no los ve.
- Los dos están localizados a la vez entre el 40% y el 86% de cada asalto. El resto no cuenta y en el vídeo sale "Sin localizar".
- Son aficionados con casco y camiseta de color. Con el torso desnudo no se ha medido.
- Las cifras son de asaltos leídos antes de que el lector eligiera a los dos como pareja. Al revisar 8 fotogramas en que cambia, 6 quedan mejor.
- La guardia (diestro o zurdo) se toma de todos los asaltos de cada uno, como un dato de ficha.

## Taekwondo real: qué patada viene

```
pip install -e ".[lab]"
python -m rivalcast fetch taekwondo-2015-1        # y taekwondo-2015-2, taekwondo-2019
python -m rivalcast bout videos/20150708_taekwondo-2015-1.mp4 --fixed --start 0:05 --end 14:57 --out kicks/lamonte.npz
python -m rivalcast bout videos/20150708_taekwondo-2015-2.mp4 --fixed --start 0:05 --end 5:16 --out kicks/lee.npz
python -m rivalcast bout videos/20191025_taekwondo-2019.mp4 --start 6:48.7 --end 7:39.7 --out kicks/2019.npz
python -m rivalcast kicks kicks --lab carpeta_con_los_C3D                       # el examen
python -m rivalcast kicks kicks --video videos/20150708_taekwondo-2015-1.mp4 --bout lamonte --start 1:25.5 --end 1:43 --out patadas.mp4
```

Para cada peleador: si llega una patada en 0,4 segundos y, si llega, **con qué pierna** (adelantada o atrasada), **de qué tipo** (recta, circular o giratoria)
y **a qué altura** (pierna, cuerpo o cabeza). Cuando llega, se mide cuál fue. Nadie ha etiquetado nada.

El arranque de una patada se aprende de kárate medido en 3D en laboratorio (Kyokushin, [CC0](https://doi.org/10.6084/m9.figshare.c.4981073), 9,9 GB, se baja aparte):
2.513 patadas de 37 personas. Lo demás se ajusta con combates reales. Son tres, y **cada uno se predice solo con lo aprendido en los otros dos**.

**¿Llega una patada en 0,4 segundos?** Sin contar descansos ni a los que están lejos.

| Combate | Patadas | Error frente a decir la frecuencia | Orden |
|---|---|---|---|
| Lamonte, 2015 | 23 | 52% menor (42 a 62) | 88% |
| Lee, 2015 | 33 | 38% menor (24 a 49) | 89% |
| Buset contra Achitkhuu, 2019 | 17 | 40% menor (21 a 51) | 82% |

"Orden" es la frecuencia con que da más probabilidad a un momento con patada que a uno sin ella; el azar es 50%.
Los tres juntos: dice 10% y pasa el 10% (n = 1.242), dice 32% y pasa el 31% (n = 380), dice 69% y pasa el 64% (n = 283).

**¿Y antes de que la pierna arranque?** Patadas que llegarán entre 0,4 y 1,2 segundos después (`habits.py`).

| | Error frente a decir la frecuencia |
|---|---|
| Distancia al rival, aprendida de otros | 7% menor (1 a 12) |
| Más cuánto patea él, aprendido en el propio combate | **17% menor (10 a 24)** |

- Al empezar, cada peleador cuenta como los demás; su historial pesa más cuantos más segundos se le han visto. Dar a los demás un peso de 30, 60 o 120 segundos deja la mejora entre el 15% y el 18%.
- Casi todo lo que se gana es saber **cuánto** patea, no el instante: dentro de cada combate el orden es 65%, 64% y 45%. En el de 2019, que dura 51 segundos, no acierta el momento.
- Por combates: Lamonte 25% (13 a 37), 2019 18% (11 a 22), Lee 4% (-8 a 13), que por sí solo no demuestra nada.
- 21 de las 73 patadas llegan menos de 1,5 segundos después de una del rival. Se probó como señal: ayuda en dos combates y empeora en el de Lee, así que no se usa.
  Tampoco se usan amagos, vaivén ni bote: con tres combates, sumarlos empeora.
- Estas pruebas se hicieron sobre los mismos tres combates. Falta confirmarlo en otros.

**¿Cuál?** Aciertos, y entre paréntesis lo que acertaría decir siempre lo más frecuente (n = 52 a 56 patadas).

| Segundos antes | Pierna | Tipo | Altura |
|---|---|---|---|
| 0,4 | 69% (76%) | 64% (68%) | 93% (93%) |
| 0,3 | 73% (73%) | 65% (67%) | 93% (93%) |
| 0,2 | **87% (75%)** | 77% (67%) | 93% (93%) |
| 0,1 | **91% (73%)** | 78% (65%) | 93% (93%) |

- **Pierna: sí se anticipa.** Dos décimas antes el error es un 44% menor (16 a 66); una décima antes, un 62% (42 a 77).
- **Tipo: hay indicios.** 26% menor a tres décimas (11 a 39), pero a dos el intervalo toca el cero (-1 a 46). Faltan patadas.
- **Altura: no se anticipa.** Casi todas van al cuerpo (68 de 73). El porcentaje que sale es la costumbre: la de todos, corregida con lo que él lleva lanzado.
- A cuatro décimas no se sabe nada de cuál será.

**El tipo se mide por el giro de la cadera** en el medio segundo largo anterior: menos de 45° es recta (frontal, lateral, de corte o descendente), más es circular, y más de 150°
hacia atrás, giratoria. Con el nombre que da el laboratorio se confundían recta y circular: en taekwondo se arma de otra forma. Revisado a ojo en 17 patadas claras, coincide en 16.

**¿Encuentra las patadas?** Revisadas en la imagen 69 detecciones de los dos combates de 2015, unas 8 eran una pierna mal leída junto al árbitro; con las reglas de después quedan 56.
El marcador enseña lo que se escapa: de seis subidas de 3 o 4 puntos, varias patadas ocurren justo detrás del árbitro y no se ven. No se ha contado el total de las que faltan.

Límites:

- Las reglas de lectura se ajustaron mirando estos combates. Falta medirlo en otros.
- Necesita petos y cascos azul y rojo, y pantalón blanco. `--fixed` da por hecho que la cámara no se mueve.
- En taekwondo no hay patadas a la pierna: esa altura solo se ha visto en laboratorio. En MMA y kickboxing falta por medir.
- En plena patada la imagen sale movida y el pie se lee bien uno o dos fotogramas.

## MMA real: ¿sirve en una disciplina que no ha visto?

```
python -m rivalcast fetch mma-2024-1
python -m rivalcast cage videos/20240413_mma-2024-1.mp4 --clock 915,960,1025,1080
```

`cage` lee un programa con cámaras fijas: sabe cuándo se pelea por el reloj de la pantalla, separa las cámaras, encuentra la lona y dice si están de pie o en el suelo.
En 30 segundos al azar revisados a ojo falló claramente en uno. De pie sigue a los dos peleadores, y sus asaltos se leen igual que los de boxeo.

**La prueba.** El modelo aprendido solo en boxeo, sin tocar nada, en tres combates de MMA donde se comprobó que sigue a los dos (18 golpes, 558 momentos):

| | Orden | Error |
|---|---|---|
| Mirar solo la distancia | 56% | |
| **Modelo de boxeo** | **68% (55 a 81)** | 3,6% menor que con la media de esa MMA (-1,1 a 9,8) |

- Ordena los momentos mejor que el azar en un deporte que no ha visto. **No está demostrado que reduzca el error**: el intervalo incluye el cero y son muy pocos golpes.
- La patada que sale en el vídeo viene del modelo de kickboxing (abajo). En MMA no se ha podido medir: en todo el programa solo hay una o dos claras.
- Los derribos no se predicen: hay unos 20, y con eso no se aprende. El 79% del tiempo de pelea es suelo.
- Todos llevan camiseta negra, árbitro incluido. En los combates de mucho agarre los confunde y no se han usado.
- Es un torneo del ejército de EE. UU. de 2024. No hay más programas completos de MMA de dominio público localizados; los de 2012 ya no existen en el servidor.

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

- La predicción técnica a técnica de `train` y `video` solo se ha medido en peleas sintéticas (`selftest`). La de cada mano en boxeo (arriba) y la de puño o patada (abajo), en peleas reales. **Falta medirlo con peleas de la UFC.**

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

**¿Y a dónde va la patada?** Con estos datos no se puede saber. 133 patadas anotadas (51 a la pierna, 58 al cuerpo, 24 a la cabeza), cada combate aprendiendo de los otros:

| Momento | Error frente a decir la frecuencia de cada destino | Aciertos |
|---|---|---|
| Medio segundo antes | 0,4% mayor (1,3 mayor a 0,4 menor) | 36% frente a 33% |
| Durante la patada | 1,0% menor (0,0 a 2,0) | 45% frente a 33% |

El detector con que se sacaron los puntos pierde el pie en plena patada: en las altas, el pie sale tan bajo como en las bajas. La rodilla y la mano sí se mueven a su tiempo.
Con patadas bien seguidas, en laboratorio sí se distingue (arriba, en taekwondo).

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
