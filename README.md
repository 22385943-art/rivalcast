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
python -m rivalcast fetch                 # lista
python -m rivalcast fetch army-2012-4     # 4 finales de MMA del ejército de EE. UU., 720p, cerca de 1 GB
```

Son de dominio público (DVIDS). No incluyen a nadie de la UFC: los vídeos de la UFC tienen dueño y no se descargan desde aquí.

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

## Otras disciplinas y otros deportes

- **Contacto.** `read --discipline boxing` (o `kickboxing`, `muaythai`, `taekwondo`, `mma`). Todas comparten catálogo y modelo: lo aprendido en boxeo sirve para las manos en MMA.
- **Cualquier duelo de uno contra uno.** `train --auto` descubre los movimientos solo, sin catálogo, y los describe por lo que hace el cuerpo ("La pierna trasera alta y adelante").
- **Deportes con balón o de equipo.** El modelo y los gráficos sirven tal cual, pero falta leer el balón y a más de dos jugadores.

Para dar nombres propios a un deporte se crea un `Sport` (`schema.py`) con sus acciones y su detector. El modelo no se toca.

## Técnicas de contacto

Jab y directo (cabeza, cuerpo) · gancho (mano delantera o trasera; cabeza, cuerpo) · overhand · uppercut (delantera, trasera) ·
patada delantera o trasera: calf kick, low kick, al cuerpo, a la cabeza, frontal · patada giratoria · rodilla (delantera, trasera) · entrada a las piernas.

Se añaden en `schema.py` (catálogo) y `kinematics.py` (`detect`).

## Cómo funciona

1. **Quién es quién.** Antes de empezar mira 48 fotogramas repartidos por la pelea y aprende cómo van vestidos los dos peleadores y el árbitro. MoveNet los localiza y BlazePose saca su pose 3D.
2. **Ángulo de cámara.** Todo se mide en el eje entre los dos peleadores, no en el de la imagen.
3. **Técnicas** detectadas por la trayectoria 3D de manos, pies y cadera. La altura de una patada se compara con las rodillas, la cadera y el cuello del rival.
4. **El futuro es la etiqueta.** El modelo ve solo el pasado y aprende qué empieza entre 0,2 y 1,2 s después.
5. **Él frente a similares.** Parte de quienes pelean como él y su propio tape lo corrige según la evidencia. El reparto se ajusta solo.
6. **Variante.** Dentro de cada familia, vota cada técnica pasada según lo parecida que fue la situación.

## Límites conocidos

- Las precisiones medidas son sobre peleas sintéticas (`selftest`) . Con imagen real solo se ha probado en una foto y en 7 fotogramas de un combate de kickboxing. **Falta medirlo con peleas de la UFC.**
- Suelo, clinch y pelea contra la valla: se leen mal o no se leen. Esos planos no cuentan para aprender.
- Con la cámara casi alineada con los dos (uno tapa al otro) baja la precisión.
- No distingue si el golpe entra ni si es una finta.
- Pocas peleas dan porcentajes cercanos a su media. Es lo correcto: no hay evidencia para más.

Usa vídeo sobre el que tengáis derechos.
