# Componentes de terceros

| Componente | Archivos | Autor | Licencia |
|---|---|---|---|
| BlazePose (MediaPipe) | `models/pose_*.tflite` | Google | Apache 2.0 |
| MoveNet MultiPose, convertido a ONNX y con entrada de tamaño variable | `models/movenet_multipose.onnx` | Google | Apache 2.0 |
| YOLOX-s, sin cambios (versión 0.1.1rc0, https://github.com/Megvii-BaseDetection/YOLOX) | `models/yolox_s.onnx` | Megvii | Apache 2.0 |
| Inter | `assets/Inter-*.otf` | The Inter Project Authors | SIL Open Font License 1.1 |

Texto de las licencias en `licenses/`. Las peleas no se incluyen en el repositorio.

Datos que usa la parte de baloncesto (`court.py`, `court_video.py`), tampoco incluidos en el repositorio:

- **TrackID3x3**, de Yamada et al. (https://github.com/open-starlab/TrackID3x3), licencia CC BY 4.0. El vídeo que se genera a partir de su clip está recortado, ampliado y ralentizado, sin las marcas que traía dibujadas, y lleva los gráficos encima. Hay que mantener el crédito que aparece en la imagen.

Datos que usan `skeletons.py` y `strikes.py`, tampoco incluidos en el repositorio:

- **StrikeMetrics**, de Sean Sippel, Joseph Cherinet y Chris Mostert (https://github.com/sswhitehat/StrikeMetrics---Kickboxing-AI-Tool), licencia MIT. Son coordenadas y anotaciones sacadas de emisiones de ONE Championship y Glory. La licencia es de los autores de los datos, no de las promotoras: antes de un uso comercial hay que revisarlo.

Datos que usan `lab.py` y `kicks.py`, tampoco incluidos en el repositorio:

- **Optical motion capture dataset of selected techniques in beginner and advanced Kyokushin karate athletes**, de Agnieszka Szczęsna, Monika Błaszczyszyn y Magdalena Pawlyta (Scientific Data, 2021, https://doi.org/10.6084/m9.figshare.c.4981073), CC0.

Vídeos que descarga `fetch`, tampoco incluidos en el repositorio:

- **DVIDS** (https://www.dvidshub.net), obra del Gobierno de EE. UU., dominio público. El vídeo que se genera está ampliado y lleva los gráficos encima. La aparición de imágenes del Departamento de Defensa de EE. UU. no implica ni constituye su respaldo. `assets/dvids_names.json` recoge los apellidos que muestran los rótulos de la propia retransmisión.
