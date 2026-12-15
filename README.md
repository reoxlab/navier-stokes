# navier-stokes (Reox Lab)

Simulación 2D propia de las ecuaciones de **Navier–Stokes incompresibles** en la cavidad cuadrada con tapa móvil (*lid-driven cavity*) y renderizado vertical 9:16 ($1080 \times 1920$, $30\text{ fps}$, $45,0\text{ s}$).

**Simulado con Python/Numba** · **Música propia CC0 1.0**

---

## Qué incluye este repositorio

- `src/solver.py`: Solver 2D en Python/Numba con formulación vorticidad–función de corriente ($\omega$–$\psi$).
- `src/simular.py`: Ejecutor CLI para correr $Re = 100$ y $Re = 1000$ en malla $129 \times 129$, medir métricas físicas y guardar instantáneas en `data/`.
- `src/render.py`: Renderizador de vídeo vertical 9:16 (`video/navier-stokes-9x16-v100.mp4`), portada (`video/navier-stokes-portada.png`) y fotogramas clave (`video/frames/`), con trazadoras lagrangianas acopladas al campo real $(u, v)$.
- `tests/test_fisica.py`: Suite de pruebas `pytest` sobre condiciones de frontera, incompresibilidad, cálculo de $Re$, sentido de giro del vórtice, tendencia física con $Re$, energía cinética y ausencia de `NaN`/`inf`.
- `INFORME.md`: Resultados medidos reales, convergencia, salida de `pytest`, `ffprobe`, MD5 y estado de remotos.

---

## Cómo ejecutar

Desde la raíz del proyecto (`/home/rixuko/navier-stokes`):

### 1. Pruebas físicas (`pytest`)

```bash
python3 -m pytest -v
```

### 2. Correr simulaciones y guardar datos

```bash
python3 -m src.simular
```

Genera `data/simulaciones_129.npz` y `data/metricas.json`.

### 3. Renderizar vídeo 9:16, portada y fotogramas clave

```bash
python3 -m src.render
```

Genera `video/navier-stokes-9x16-v100.mp4`, `video/navier-stokes-portada.png` y `video/frames/`.

---

## Método numérico y ecuaciones

Se resuelven las ecuaciones de Navier–Stokes incompresibles bidimensionales en un dominio cuadrado $[0, L] \times [0, L]$ ($L = 1,00\text{ m}$), con tapa superior deslizando a $U = 1,00\text{ m/s}$ en $+x$ y condición de no deslizamiento en las tres paredes restantes:

$$\frac{\partial \omega}{\partial t} + u \frac{\partial \omega}{\partial x} + v \frac{\partial \omega}{\partial y} = \nu \nabla^2 \omega, \qquad \nabla^2 \psi = -\omega, \qquad u = \frac{\partial \psi}{\partial y}, \quad v = -\frac{\partial \psi}{\partial x}$$

- **Malla:** $129 \times 129$ nodos uniformes ($h = 1/128\text{ m}$).
- **Advección de vorticidad:** Esquema upwind de segundo orden (SOU) en el interior y upwind de primer orden en el anillo adyacente a las paredes.
- **Ecuación de Poisson ($\nabla^2 \psi = -\omega$):** Multigrid geométrico en ciclo V (2 pre-suavizados y 2 post-suavizados Gauss-Seidel rojo-negro, restricción *full-weighting* y prolongación bilineal), con $\psi = 0$ en los cuatro bordes.
- **Vorticidad en paredes:** Fórmula de Thom de primer orden ($\omega_{\text{tapa}} = -2(\psi_{n-2} + h U)/h^2$).
- **Incompresibilidad discreta:** El cálculo centrado de $(u, v)$ a partir de $\psi$ con $\psi = 0$ en paredes anula la divergencia discreta en todos los nodos interiores hasta precisión de máquina ($\sim 10^{-15}\text{ s}^{-1}$).

---

## Créditos y licencia

- **Simulación numérica:** Simulado con Python/Numba (código propio en `src/solver.py`).
- **Música:** Música propia CC0 1.0 (tema ambiente Reox Lab, $-14\text{ LUFS}$).
- **Licencia del código:** Licencia MIT (uso, modificación y redistribución permitidos conservando el aviso de licencia).
