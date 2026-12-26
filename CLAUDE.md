# Reglas del proyecto

- Prosa y comentarios en español; código e identificadores en inglés.
- Cero parches: lee el archivo fuente antes de tocarlo y arregla la causa.
- Presupuesto 0: nada de datos ni servicios de pago. Sin etiquetado manual.
- El contexto del modelo es causal. `test_context_never_sees_the_future` no se relaja nunca.
- Partición siempre cronológica y por peleas enteras; nunca mezclar fotogramas de una pelea entre train y test.
- Un cambio en el modelo solo entra si mejora `mezcla` frente a `frecuencia_habitual` en validación. El test se mira al final.
- Todo número mostrado de un hábito lleva muestra (`n`) e intervalo.
- La simulación prueba el código, no el deporte. No presentar sus resultados como reales.
- Dependencias con licencia apta para uso comercial (evitar AGPL, como Ultralytics YOLO, mientras no se decida).

- Los gráficos van siempre sobre el vídeo real. Nada de muñecos ni recreaciones.
- Ninguna medida en coordenadas de la imagen: todo en el eje entre los dos peleadores.

Comandos: `python -m pytest`, `python -m rivalcast selftest`.
