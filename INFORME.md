# INFORME — navier-stokes (Reox Lab, v1.0.0)

Informe técnico de verificación física, numérica, audiovisual y de entregables para el proyecto **navier-stokes** (Reox Lab, estreno programado **mié 2027-04-21 19:00 CST**).

---

## 1. Parámetros de malla, paso temporal y convergencia

- **Formulación:** Navier–Stokes 2D incompresibles en vorticidad–función de corriente ($\omega$–$\psi$), solver propio en **Python/Numba** (`src/solver.py`).
- **Dominio:** Cavidad cuadrada de lado $L = 1,00\text{ m}$, tapa superior móvil a $U = 1,00\text{ m/s}$ en $+x$, resto de paredes sin deslizamiento ($u = v = 0$).
- **Discretización:** Malla uniforme $129 \times 129$ nodos ($h = L / 128 = 0,0078125\text{ m}$), esquema upwind de segundo orden (SOU) para advección de $\omega$, multigrid geométrico en ciclo V para $\nabla^2 \psi = -\omega$, frontera de vorticidad de Thom de primer orden y velocidades centradas de segundo orden.
- **Criterio de convergencia a estado estacionario:** tras $t_{\min} = 5,0\text{ s}$, tanto el cambio relativo por unidad de tiempo de $\omega$ (norma $L_2$) como el de $\psi$ (norma $L_\infty$) deben caer por debajo de $1,0 \times 10^{-6}\text{ s}^{-1}$, manteniendo el residuo máximo de Poisson $|\nabla^2 \psi + \omega|_\infty < 1,0 \times 10^{-7}\text{ s}^{-1}$.

---

## 2. Números reales medidos por caso

| Magnitud medida | $Re = 100$ | $Re = 1000$ |
| :--- | :--- | :--- |
| Viscosidad cinemática $\nu$ | $0,0100\text{ m}^2/\text{s}$ | $0,00100\text{ m}^2/\text{s}$ |
| $Re$ calculado ($U \cdot L / \nu$) | $100,0$ | $1000,0$ |
| Malla | $129 \times 129$ ($h = 0,0078125\text{ m}$) | $129 \times 129$ ($h = 0,0078125\text{ m}$) |
| Paso temporal $\Delta t$ | $0,0009765625\text{ s}$ | $0,001953125\text{ s}$ |
| CFL máximo / número difusivo | $0,1250$ / $0,1600$ | $0,2500$ / $0,0320$ |
| Tiempo físico simulado / pasos | $24,25\text{ s}$ ($24\,832$ pasos) | $83,25\text{ s}$ ($42\,624$ pasos) |
| Estado estacionario alcanzado | Sí (`convergido = True`) | Sí (`convergido = True`) |
| Residuo final $\omega$ (relativo / s) | $3,637 \times 10^{-7}\text{ s}^{-1}$ | $4,234 \times 10^{-7}\text{ s}^{-1}$ |
| Residuo final $\psi$ (relativo / s) | $8,786 \times 10^{-7}\text{ s}^{-1}$ | $9,840 \times 10^{-7}\text{ s}^{-1}$ |
| Residuo máximo de Poisson | $3,525 \times 10^{-10}\text{ s}^{-1}$ | $1,003 \times 10^{-9}\text{ s}^{-1}$ |
| Centro del vórtice primario $(x/L, y/L)$ | $(0,6148;\; 0,7373)$ | $(0,5289;\; 0,5696)$ |
| Distancia euclidiana al centro $(0,50;\; 0,50)$ | $0,2637\text{ m}$ | $0,0753\text{ m}$ |
| $|\psi|$ máximo | $0,10355\text{ m}^2/\text{s}$ | $0,11871\text{ m}^2/\text{s}$ |
| $\psi$ en el centro (con signo) | $-0,10355\text{ m}^2/\text{s}$ | $-0,11871\text{ m}^2/\text{s}$ |
| $\psi$ positivo máximo (remolinos esquina) | $1,335 \times 10^{-5}\text{ m}^2/\text{s}$ | $1,945 \times 10^{-3}\text{ m}^2/\text{s}$ |
| Velocidad máxima interior | $0,9525\text{ m/s}$ | $0,8952\text{ m/s}$ |
| $|\omega|$ máximo interior | $64,822\text{ s}^{-1}$ | $73,546\text{ s}^{-1}$ |
| $|\omega|$ máximo total (singularidad esquina tapa $-2U/h$) | $256,000\text{ s}^{-1}$ | $256,000\text{ s}^{-1}$ |
| Energía cinética específica media | $0,035918\text{ m}^2/\text{s}^2$ | $0,045634\text{ m}^2/\text{s}^2$ |
| Divergencia discreta máxima interior | $7,105 \times 10^{-15}\text{ s}^{-1}$ | $7,105 \times 10^{-15}\text{ s}^{-1}$ |
| Tiempo de ejecución (CPU) | $28,02\text{ s}$ | $48,09\text{ s}$ |

**Validación física:** A $Re = 1000$ el centro del vórtice primario está a $0,0753\text{ m}$ del centro geométrico de la cavidad frente a $0,2637\text{ m}$ a $Re = 100$ (aproximadamente $3,5\times$ más cercano al centro), y los remolinos secundarios de esquina crecen más de dos órdenes de magnitud en intensidad de $\psi$ positiva.

---

## 3. Salida de pruebas físicas (`pytest`)

Comando ejecutado tras los últimos cambios en `src/`:

```text
$ python3 -m pytest -v
============================= test session starts ==============================
platform linux -- Python 3.14.4, pytest-9.2.0, pluggy-1.7.0 -- /usr/bin/python3
cachedir: .pytest_cache
rootdir: /home/rixuko/navier-stokes
plugins: anyio-4.16.0, typeguard-4.4.4
collecting ... 
collected 7 items                                                              

tests/test_fisica.py::test_condiciones_frontera PASSED                   [ 14%]
tests/test_fisica.py::test_incompresibilidad PASSED                      [ 28%]
tests/test_fisica.py::test_reynolds_calculado PASSED                     [ 42%]
tests/test_fisica.py::test_sentido_giro_y_ubicacion_vortice_primario PASSED [ 57%]
tests/test_fisica.py::test_tendencia_reynolds_y_convergencia PASSED      [ 71%]
tests/test_fisica.py::test_energia_cinetica_y_campos_finitos PASSED      [ 85%]
tests/test_fisica.py::test_validacion_parametros_solver PASSED           [100%]

========================= 7 passed in 110.44s (0:01:50) =========================
```

---

## 4. Verificación del vídeo máster, música y fotogramas

- **Archivo máster:** `video/navier-stokes-9x16-v100.mp4`
- **Portada:** `video/navier-stokes-portada.png` ($1080 \times 1920$)
- **MD5 del máster:** `5277a93f5c6e2aa115e354962ef24f75`
- **Tamaño:** `45 653 681` bytes ($\approx 43,5\text{ MiB}$, por debajo de $50\text{ MB}$; no requirió recompresión adicional).
- **Variante musical seleccionada:**
  - Cálculo por hash del slug: `md5("navier-stokes") = ec0f6ed9ce48c0c15e567e5cc859fca7`.
  - `int("ec0f6ed9ce48c0c15e567e5cc859fca7", 16) % 3 = 1`.
  - Orden `[épica, ambiente, pulso]` → índice `1` = **`ambiente`**.
  - Archivo usado: `/home/rixuko/musica-reoxlab/reoxlab-tema-ambiente-45s-norm.wav` ($45,0\text{ s}$, $-14\text{ LUFS}$). Música propia CC0 1.0.
- **Salida resumida de `ffprobe`:**

```text
[STREAM]
index=0
codec_name=h264
codec_type=video
width=1080
height=1920
r_frame_rate=30/1
nb_frames=1350
[/STREAM]
[STREAM]
index=1
codec_name=aac
codec_type=audio
sample_rate=48000
channels=2
nb_frames=2111
[/STREAM]
[FORMAT]
format_name=mov,mp4,m4a,3gp,3g2,mj2
duration=45.000000
size=45653681
bit_rate=8116209
[/FORMAT]
```

- **Fotogramas clave inspeccionados visualmente en `video/frames/`:**
  - `frame_t01s_gancho.png` ($t = 1,0\text{ s}$)
  - `frame_t15s_cambio.png` ($t = 15,0\text{ s}$)
  - `frame_t22s_codigo.png` ($t = 22,0\text{ s}$)
  - `frame_t39s_veredicto.png` ($t = 39,0\text{ s}$)
  - `frame_t43_5s_tarjeta.png` ($t = 43,5\text{ s}$)

---

## 5. Graphify y estado de remotos Git (bloqueos exactos)

- **Graphify local:** ejecutado con éxito (`graphify extract . --code-only` y `graphify cluster-only . --no-label`), generando `120` nodos, `244` aristas y `13` comunidades en `graphify-out/` (excluido de Git vía `.gitignore`).
- **Gitea (`ssh://git@192.168.1.113:2222/fpena/navier-stokes.git`):**
  - Resultado exacto de `git ls-remote`:
    ```text
    error:
    error: Cannot find repository fpena/navier-stokes
    error:
    fatal: Could not read from remote repository.
    ```
  - Acción tomada: repositorio inicializado en local en rama `dev` (`git init -b dev`), sin push a remoto al no existir el repositorio en Gitea.
- **GitHub (`reoxlab/navier-stokes`):**
  - Bloqueo exacto al comprobar CLI autenticada:
    ```text
    bash: line 1: gh: command not found
    ```
  - Acción tomada: se omite creación/push en GitHub conforme a SPEC.md al no existir `gh` disponible ni credenciales nuevas.
