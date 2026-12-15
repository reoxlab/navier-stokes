# SPEC — navier-stokes (Reox Lab, v1.0.0)

Vídeo Reox Lab «Navier-Stokes» para el **mié 2027-04-21 19:00 CST**.
Aprobado por Francisco el 2026-12-14 23:19 CST («lanzar todo lo pendiente»).
Todo el trabajo en **Magi** (HAL dormida: no despertarla). Sin secretos impresos.

## 1. Idea y física (honesta y medida)

Pregunta gancho: **«¿Por qué una tapa que se desliza arrastra todo el fluido?»**

Simulación 2D de las ecuaciones de **Navier–Stokes incompresibles** en la
**cavidad con tapa móvil** (lid-driven cavity), con solver propio en
**Python/Numba** (formulación vorticidad–función de corriente u otra
equivalente y verificable; si eliges otra, justifícala en el README):

- ∂ω/∂t + u·∇ω = ν∇²ω, ∇²ψ = −ω, u = ∂ψ/∂y, v = −∂ψ/∂x.
- Cavidad cuadrada de lado L = 1,00 m (declarado como ejemplo), tapa superior
  a U = 1,00 m/s, resto de paredes sin deslizamiento.
- Dos casos con el mismo encuadre y la misma escala de color:
  **Re = 100** (ν = 0,0100 m²/s) y **Re = 1000** (ν = 0,00100 m²/s),
  Re = U·L/ν.
- Malla ≥ 129×129, paso temporal que cumpla CFL y estabilidad difusiva;
  documenta malla, dt, tiempo simulado y criterio de convergencia/estado
  estacionario alcanzado (residuo o cambio relativo por unidad de tiempo).
- **Números reales medidos, sin inflar.** Mide y reporta como mínimo, por caso:
  posición del centro del vórtice primario (x/L, y/L), |ψ| máximo,
  velocidad máxima interior, vorticidad máxima en valor absoluto, y el
  residuo final de convergencia. Si algún número no converge, se dice.
- Validación: el centro del vórtice a Re = 1000 debe estar más cerca del
  centro de la cavidad que a Re = 100 (tendencia física conocida); si tu
  solver no lo reproduce, no lo maquilles: ajusta malla/dt hasta que la
  física salga o reporta el bloqueo con evidencia.

### Tests (pytest, en verde, salida pegada en INFORME.md)

Tests de física básica, como mínimo:

1. Condiciones de frontera: u = U en la tapa, u = v = 0 en las demás paredes.
2. Incompresibilidad: divergencia máxima del campo final por debajo de una
   tolerancia declarada y justificada.
3. Re calculado = U·L/ν para ambos casos.
4. El vórtice primario gira en el sentido correcto (horario con tapa hacia +x)
   y su centro está dentro de la cavidad.
5. Tendencia Re: centro del vórtice a Re = 1000 más central que a Re = 100
   (o distancia al centro menor), con los valores medidos.
6. Energía cinética media finita y mayor que cero; sin NaN/inf en los campos.

## 2. Formato Reox Lab (obligatorio, guía de marca 2026-12-06/07/14)

- **1080×1920 nativo, 30 fps, 45,0 s exactos** (la música dura 45,0 s).
- Paleta: carbón `#131315`, vino `#80001E`, dorado `#CCA757`. Tipografía
  Montserrat (en Magi: `/home/rixuko/.fonts/Montserrat-Variable.ttf`);
  DejaVu Sans Mono solo para el fragmento de código.
- **Abre con la simulación ya en movimiento** (fotograma 0: campo de velocidad
  o líneas de corriente moviéndose) + pregunta breve en grande, 1 línea.
  **Nunca panel de código al abrir**, sin portada estática.
- **Logo v2 circuito dorado visible** en cabecera junto a «REOX LAB» desde el
  fotograma 0 (no basta el texto). Activo: copia
  `/home/rixuko/ecuacion-continuidad/assets/logo-v2.png` a `assets/logo-v2.png`
  y úsalo; verifica en fotogramas que el gráfico se ve.
- Pastilla de crédito bajo la cabecera: **«Simulado con Python/Numba»**
  (herramienta citada en pantalla y en docs; es simulación propia, no OpenFOAM).
- La simulación **llena el cuadro 9:16**: paneles grandes, sin aire vacío.
  Zonas seguras: nada crítico en los ~180 px superiores, ~320 px inferiores
  ni ~130 px del borde derecho inferior. Título 60–72 px, dato principal
  48–56 px, créditos 36–44 px a 1080p. Una cifra por plano.
- **Español y sistema métrico**, coma decimal siempre (`1,00 m/s`), sin
  anglicismos en pantalla («remolino», no «vortex» como rótulo principal;
  «vorticidad» sí es el término técnico en español).
- **Sin leyenda de crédito** a autor/fuente original en vídeo ni textos
  (regla 2026-12-07). La cavidad con tapa móvil es un caso clásico de libro;
  en README/INFORME sí se documenta el método.
- **Música**: tema Reox Lab, variante por hash del slug:
  `md5("navier-stokes") mod 3 = 1` con orden [épica, ambiente, pulso] →
  **ambiente**: `/home/rixuko/musica-reoxlab/reoxlab-tema-ambiente-45s-norm.wav`
  (master −14 LUFS). Crédito: «Música propia CC0 1.0» en textos y docs.
- **Toda función comentada en español** (docstring: qué hace, parámetros,
  qué devuelve, lo no obvio: unidades, supuestos, casos límite). Sin
  excepciones, incluidos tests y scripts.

### Estructura 45 s (esqueleto maestro)

1. **0–3 s Gancho:** cavidad Re = 1000 ya en movimiento (trazadoras o líneas
   de corriente animadas sobre el campo), pregunta en grande:
   «¿Por qué una tapa arrastra todo el fluido?» Cero código.
2. **3–10 s Referencia:** caso Re = 100; se señala la tapa a 1,00 m/s y el
   vórtice primario; una cifra (p. ej. posición del centro del vórtice).
3. **10–20 s Cambio:** mismo encuadre y escala, Re = 1000 (ν diez veces
   menor); el vórtice se centra y aparecen remolinos de esquina si salen;
   una medición.
4. **20–24 s Núcleo técnico:** sobre la simulación, fragmento fijo de
   **1–6 líneas clave** del solver (letra grande, ≤45 caracteres por línea,
   sin recorte a la derecha), p. ej. el paso de advección–difusión de ω y
   el Poisson de ψ. El archivo completo queda en el repo.
5. **24–36 s Contraste:** alterna Re = 100 / Re = 1000 con la misma escala de
   color (m/s) y marca dónde divergen (centro del vórtice señalado en ambos).
6. **36–42 s Veredicto:** responde la pregunta sobre el resultado visible;
   cifra principal con contexto («media»/estado estacionario, medido).
   Ecuación de Navier–Stokes en pantalla de forma breve y legible
   (p. ej. «∂u/∂t + (u·∇)u = −∇p/ρ + ν∇²u») sin bloque académico.
7. **42–45 s Tarjeta final (3 s):** fondo vino `#80001E`, «¡Suscríbete!» en
   dorado, «Ciencia y tecnología sin humo» en blanco, `@reoxlab` en dorado,
   logo v2 visible.

Escala de color común y legible (m/s) en los paneles de simulación, fuera de
las zonas inseguras. Si usas trazadoras, que se muevan con el campo calculado
(no animación decorativa desconectada de la solución).

## 3. Entregables en /home/rixuko/navier-stokes/

- `src/` solver + render (Python/Numba), `tests/` pytest en verde.
- `video/navier-stokes-9x16-v100.mp4` — máster verificado con ffprobe
  (1080×1920, 30 fps, 45,0 s, pista de audio presente).
- `video/navier-stokes-portada.png` — portada 1080×1920 (fotograma
  representativo con título legible y logo).
- `video/frames/` fotogramas leídos: t≈1 s (gancho), t≈15 s (cambio),
  t≈22 s (código), t≈39 s (veredicto), t≈43,5 s (tarjeta). **Léelos tú**
  y corrige texto recortado, cifras tapadas o paneles ilegibles antes de cerrar.
- `INFORME.md` — números medidos por caso, malla/dt/tiempo simulado,
  convergencia, salida de tests, ffprobe resumido, **MD5 del máster**,
  variante de música y cómo se eligió, bloqueos exactos si los hay.
- `README.md` — qué es, cómo correr solver/tests/render, método y ecuaciones,
  «Simulado con Python/Numba», «Música propia CC0 1.0», licencia del código.
- `.gitignore` con `graphify-out/`, `__pycache__/`, salidas pesadas intermedias
  (el máster y la portada SÍ van al repo si pesan razonable; si el mp4 pasa de
  ~50 MB, recomprime a CRF que lo deje por debajo sin bajar de 1080×1920 y
  anótalo).
- Graphify local si está disponible (`graphify extract . --code-only` +
  `graphify cluster-only . --no-label`, con `~/.local/bin` en PATH);
  `graphify-out/` fuera de git. Si falla, anota el error exacto en INFORME.md.

## 4. Git (sin push a main jamás; trabajo en dev)

1. Antes de inicializar: `git ls-remote ssh://git@192.168.1.113:2222/fpena/navier-stokes.git`
   - Si el repo existe con referencias: clónalo y trabaja sobre ese clon en
     rama `dev` (conserva esta SPEC.md dentro del proyecto).
   - Si no existe o está vacío: `git init -b dev`, commit en `dev`, agrega
     `origin` con esa URL e intenta `git push -u origin dev` solo si el
     ls-remote respondió (repo vacío existente). Si el repo no existe,
     déjalo creado local y repórtalo tal cual en INFORME.md.
2. GitHub `reoxlab/navier-stokes`: solo si se puede **sin credenciales nuevas**
   (p. ej. `gh` ya autenticado): crea/usa el repo público, push de `dev` y
   rama por defecto `dev`. Si `gh` no está autenticado o la API rechaza
   (403 u otro), anota el error exacto y sigue; no pidas ni imprimas secretos.
3. Commits con mensajes claros en español. Nunca `push` a `main`.

## 5. Cierre

Termina con un resumen en tu salida: vídeo + MD5, números medidos de ambos
casos, tests (n/n), commits y estado de remotos (Gitea/GitHub), y cualquier
bloqueo exacto. No publiques ni programes nada en redes: eso lo hace otro
carril con crons. No toques otros proyectos de /home/rixuko salvo leer el
logo indicado.
