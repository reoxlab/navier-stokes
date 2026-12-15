"""
Solver 2D de Navier-Stokes incompresibles en formulación vorticidad-función de corriente.

Simula el flujo laminar incompresible dentro de una cavidad cuadrada con tapa
superior móvil (lid-driven cavity) usando diferencias finitas, esquema upwind de
segundo orden para advección, multigrid geométrico en V para la ecuación de
Poisson y aceleración JIT con Numba. Todas las magnitudes están en el SI.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from numba import njit


@dataclass
class ResultadosSimulacion:
    """Contiene los campos finales y las métricas físicas medidas de una corrida.

    Atributos:
        re: Número de Reynolds nominal calculado como U * L / nu (adimensional).
        nu: Viscosidad cinemática utilizada (m^2/s).
        u_lid: Velocidad tangencial de la tapa superior en dirección +x (m/s).
        lado: Longitud del lado de la cavidad cuadrada (m).
        n: Número de nodos por eje (malla n x n).
        h: Espaciado espacial uniforme (m).
        dt: Paso temporal utilizado (s).
        tiempo_simulado: Tiempo físico total simulado (s).
        pasos: Número total de pasos temporales ejecutados.
        convergido: Indica si el criterio de estado estacionario fue alcanzado.
        residuo_final_omega: Cambio relativo por unidad de tiempo de omega (1/s).
        residuo_final_psi: Cambio relativo por unidad de tiempo de psi (1/s).
        residuo_poisson: Residuo máximo de la ecuación de Poisson (1/s).
        vortice_x: Coordenada normalizada x/L del centro del vórtice primario.
        vortice_y: Coordenada normalizada y/L del centro del vórtice primario.
        psi_max_abs: Valor máximo absoluto de la función de corriente (m^2/s).
        psi_en_centro: Valor con signo de psi en el centro del vórtice (m^2/s).
        vel_max_interior: Rapidez máxima medida estrictamente en nodos interiores (m/s).
        omega_max_abs_interior: Valor absoluto máximo de omega en nodos interiores (1/s).
        omega_max_abs_total: Valor absoluto máximo de omega en toda la malla (1/s).
        energia_cinetica_media: Energía cinética específica media (1/2 * <u^2 + v^2>, m^2/s^2).
        divergencia_max: Divergencia discreta máxima en nodos interiores (1/s).
        cfl_max: Número de Courant máximo U * dt / h al final (adimensional).
        numero_difusivo: Número difusivo nu * dt / h^2 (adimensional).
        duracion_wall_s: Tiempo de cómputo en segundos.
        x: Coordenadas 1D en x (m), longitud n.
        y: Coordenadas 1D en y (m), longitud n.
        u: Campo de velocidad horizontal [j, i] (m/s).
        v: Campo de velocidad vertical [j, i] (m/s).
        psi: Campo de función de corriente [j, i] (m^2/s).
        omega: Campo de vorticidad [j, i] (1/s).
        snapshots_t: Tiempos físicos de las instantáneas guardadas (s), opcional.
        snapshots_u: Instantáneas de u [k, j, i] (m/s), opcional.
        snapshots_v: Instantáneas de v [k, j, i] (m/s), opcional.
        snapshots_psi: Instantáneas de psi [k, j, i] (m^2/s), opcional.
    """

    re: float
    nu: float
    u_lid: float
    lado: float
    n: int
    h: float
    dt: float
    tiempo_simulado: float
    pasos: int
    convergido: bool
    residuo_final_omega: float
    residuo_final_psi: float
    residuo_poisson: float
    vortice_x: float
    vortice_y: float
    psi_max_abs: float
    psi_en_centro: float
    vel_max_interior: float
    omega_max_abs_interior: float
    omega_max_abs_total: float
    energia_cinetica_media: float
    divergencia_max: float
    cfl_max: float
    numero_difusivo: float
    duracion_wall_s: float
    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    psi: np.ndarray
    omega: np.ndarray
    snapshots_t: np.ndarray | None = None
    snapshots_u: np.ndarray | None = None
    snapshots_v: np.ndarray | None = None
    snapshots_psi: np.ndarray | None = None


def _preparar_niveles_multigrid(n: int, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcula tamaños, desplazamientos y espaciados para una jerarquía multigrid.

    Parámetros:
        n: Número de nodos por lado de la malla fina (debe ser 2^k + 1 para multigrid).
        h: Espaciado de la malla fina (m).

    Devuelve:
        Tupla (ns, offsets, hs, total_size) con arreglos int64/float64 de niveles.

    Notas no obvias:
        Almacena todos los niveles contiguamente en arreglos 1D para evitar
        asignaciones de memoria dentro del ciclo Numba.
    """
    ns_list: list[int] = []
    hs_list: list[float] = []
    cur_n = n
    cur_h = h
    while cur_n >= 3 and (cur_n - 1) % 2 == 0:
        ns_list.append(cur_n)
        hs_list.append(cur_h)
        if cur_n == 3:
            break
        cur_n = (cur_n - 1) // 2 + 1
        cur_h *= 2.0

    offsets_list: list[int] = []
    offset = 0
    for sz in ns_list:
        offsets_list.append(offset)
        offset += sz * sz

    return (
        np.asarray(ns_list, dtype=np.int64),
        np.asarray(offsets_list, dtype=np.int64),
        np.asarray(hs_list, dtype=np.float64),
        offset,
    )


@njit(cache=True)
def _suavizar_rb_gs_1d(
    u_buf: np.ndarray,
    f_buf: np.ndarray,
    off: int,
    n: int,
    h: float,
    sweeps: int,
) -> None:
    """Aplica barridos Gauss-Seidel rojo-negro sobre un nivel multigrid 1D.

    Parámetros:
        u_buf: Buffer 1D que contiene los valores de solución de todos los niveles.
        f_buf: Buffer 1D con el lado derecho (-nabla^2 u = f) de todos los niveles.
        off: Desplazamiento inicial del nivel dentro de los buffers.
        n: Dimensión del nivel (malla n x n).
        h: Espaciado espacial del nivel (m).
        sweeps: Número de barridos rojo-negro completos.

    Devuelve:
        Nada; modifica u_buf in-place dentro del segmento del nivel.

    Notas no obvias:
        Los nodos de frontera permanecen fijos en cero (condición de Dirichlet).
    """
    h2 = h * h
    for _ in range(sweeps):
        for color in range(2):
            for j in range(1, n - 1):
                row = off + j * n
                i_start = 1 + ((j + color) & 1)
                for i in range(i_start, n - 1, 2):
                    idx = row + i
                    u_buf[idx] = 0.25 * (
                        u_buf[idx + 1]
                        + u_buf[idx - 1]
                        + u_buf[idx + n]
                        + u_buf[idx - n]
                        + h2 * f_buf[idx]
                    )


@njit(cache=True)
def _ciclo_v_multigrid(
    u_buf: np.ndarray,
    f_buf: np.ndarray,
    res_buf: np.ndarray,
    ns: np.ndarray,
    offsets: np.ndarray,
    hs: np.ndarray,
) -> None:
    """Ejecuta un ciclo V de multigrid geométrico para -nabla^2(u) = f.

    Parámetros:
        u_buf: Buffer de trabajo para la incógnita en todos los niveles.
        f_buf: Buffer de trabajo para el término fuente en todos los niveles.
        res_buf: Buffer de trabajo para el residuo en todos los niveles.
        ns: Número de nodos por lado en cada nivel (de fino a grueso).
        offsets: Desplazamiento inicial de cada nivel en los buffers 1D.
        hs: Espaciado espacial de cada nivel (m).

    Devuelve:
        Nada; refina in-place la solución del nivel 0 en u_buf.

    Notas no obvias:
        Usa 2 barridos de pre-suavizado y 2 de post-suavizado rojo-negro,
        restricción full-weighting y prolongación bilineal. En el nivel más
        grueso n = 3 resuelve el único nodo interior de manera exacta.
    """
    num_levels = ns.shape[0]

    # Bajada del ciclo V: suavizado -> residuo -> restricción
    for lvl in range(num_levels - 1):
        nf = ns[lvl]
        nc = ns[lvl + 1]
        of = offsets[lvl]
        oc = offsets[lvl + 1]
        hf = hs[lvl]
        inv_h2 = 1.0 / (hf * hf)

        _suavizar_rb_gs_1d(u_buf, f_buf, of, nf, hf, 2)

        # Residuo r = f + nabla^2 u en nodos interiores
        for j in range(1, nf - 1):
            row = of + j * nf
            for i in range(1, nf - 1):
                idx = row + i
                lap = (
                    u_buf[idx + 1]
                    + u_buf[idx - 1]
                    + u_buf[idx + nf]
                    + u_buf[idx - nf]
                    - 4.0 * u_buf[idx]
                ) * inv_h2
                res_buf[idx] = f_buf[idx] + lap

        # Inicializar error grueso en cero y restringir residuo (full-weighting)
        for k in range(oc, oc + nc * nc):
            u_buf[k] = 0.0
            f_buf[k] = 0.0

        for jc in range(1, nc - 1):
            jf = 2 * jc
            row_c = oc + jc * nc
            row_f = of + jf * nf
            for ic in range(1, nc - 1):
                jf_ic = row_f + 2 * ic
                f_buf[row_c + ic] = 0.0625 * (
                    4.0 * res_buf[jf_ic]
                    + 2.0
                    * (
                        res_buf[jf_ic + 1]
                        + res_buf[jf_ic - 1]
                        + res_buf[jf_ic + nf]
                        + res_buf[jf_ic - nf]
                    )
                    + res_buf[jf_ic + nf + 1]
                    + res_buf[jf_ic + nf - 1]
                    + res_buf[jf_ic - nf + 1]
                    + res_buf[jf_ic - nf - 1]
                )

    # Nivel más grueso
    last = num_levels - 1
    nl = ns[last]
    ol = offsets[last]
    hl = hs[last]
    if nl == 3:
        u_buf[ol + 4] = 0.25 * hl * hl * f_buf[ol + 4]
    else:
        _suavizar_rb_gs_1d(u_buf, f_buf, ol, nl, hl, 30)

    # Subida del ciclo V: prolongación bilineal -> post-suavizado
    for lvl in range(num_levels - 2, -1, -1):
        nf = ns[lvl]
        nc = ns[lvl + 1]
        of = offsets[lvl]
        oc = offsets[lvl + 1]
        hf = hs[lvl]

        for jc in range(nc - 1):
            jf = 2 * jc
            row_c0 = oc + jc * nc
            row_c1 = row_c0 + nc
            row_f0 = of + jf * nf
            row_f1 = row_f0 + nf
            for ic in range(nc - 1):
                c00 = u_buf[row_c0 + ic]
                c01 = u_buf[row_c0 + ic + 1]
                c10 = u_buf[row_c1 + ic]
                c11 = u_buf[row_c1 + ic + 1]
                fi = 2 * ic
                u_buf[row_f0 + fi] += c00
                u_buf[row_f0 + fi + 1] += 0.5 * (c00 + c01)
                u_buf[row_f1 + fi] += 0.5 * (c00 + c10)
                u_buf[row_f1 + fi + 1] += 0.25 * (c00 + c01 + c10 + c11)

        # Restaurar frontera de Dirichlet exactamente en cero por seguridad numérica
        for k in range(nf):
            u_buf[of + k] = 0.0
            u_buf[of + (nf - 1) * nf + k] = 0.0
            u_buf[of + k * nf] = 0.0
            u_buf[of + k * nf + nf - 1] = 0.0

        _suavizar_rb_gs_1d(u_buf, f_buf, of, nf, hf, 2)


@njit(cache=True)
def _resolver_poisson_multigrid(
    psi: np.ndarray,
    omega: np.ndarray,
    u_buf: np.ndarray,
    f_buf: np.ndarray,
    res_buf: np.ndarray,
    ns: np.ndarray,
    offsets: np.ndarray,
    hs: np.ndarray,
    tol: float,
    max_ciclos: int,
) -> float:
    """Resuelve nabla^2(psi) = -omega usando ciclos V de multigrid con arranque tibio.

    Parámetros:
        psi: Arreglo 2D [j, i] de función de corriente (m^2/s), actualizado in-place.
        omega: Arreglo 2D [j, i] de vorticidad (1/s).
        u_buf: Buffer 1D compartido de solución multigrid.
        f_buf: Buffer 1D compartido de fuente multigrid.
        res_buf: Buffer 1D compartido de residuos multigrid.
        ns: Tamaños de malla por nivel.
        offsets: Desplazamientos de nivel en buffers 1D.
        hs: Espaciados por nivel (m).
        tol: Tolerancia sobre el residuo máximo |nabla^2(psi) + omega| (1/s).
        max_ciclos: Máximo de ciclos V permitidos.

    Devuelve:
        Residuo máximo final |nabla^2(psi) + omega| en el interior (1/s).

    Notas no obvias:
        Con arranque en caliente desde el paso temporal previo suele converger a
        tol <= 1e-7 en 1 a 3 ciclos V.
    """
    n = psi.shape[0]
    h = hs[0]
    inv_h2 = 1.0 / (h * h)

    for j in range(n):
        row = j * n
        for i in range(n):
            u_buf[row + i] = psi[j, i]
            f_buf[row + i] = omega[j, i]

    res_max = 0.0
    for _ in range(max_ciclos):
        _ciclo_v_multigrid(u_buf, f_buf, res_buf, ns, offsets, hs)

        res_max = 0.0
        for j in range(1, n - 1):
            row = j * n
            for i in range(1, n - 1):
                idx = row + i
                lap = (
                    u_buf[idx + 1]
                    + u_buf[idx - 1]
                    + u_buf[idx + n]
                    + u_buf[idx - n]
                    - 4.0 * u_buf[idx]
                ) * inv_h2
                r = abs(lap + f_buf[idx])
                if r > res_max:
                    res_max = r
        if res_max < tol:
            break

    for j in range(n):
        row = j * n
        for i in range(n):
            psi[j, i] = u_buf[row + i]

    return res_max


@njit(cache=True)
def _resolver_poisson_rb_sor(
    psi: np.ndarray,
    omega: np.ndarray,
    h: float,
    omega_sor: float,
    tol: float,
    max_iter: int,
) -> float:
    """Resuelve nabla^2(psi) = -omega con SOR rojo-negro (respaldo para mallas generales).

    Parámetros:
        psi: Arreglo 2D [j, i] de función de corriente (m^2/s), actualizado in-place.
        omega: Arreglo 2D [j, i] de vorticidad (1/s).
        h: Paso espacial uniforme (m).
        omega_sor: Factor de sobrerrelajación en (1, 2).
        tol: Tolerancia de paro sobre el residuo máximo de Poisson (1/s).
        max_iter: Máximo de iteraciones rojo-negro permitidas.

    Devuelve:
        Residuo máximo final |nabla^2(psi) + omega| en el interior (1/s).

    Notas no obvias:
        Se utiliza solo si n - 1 no admite jerarquía multigrid hasta malla gruesa.
    """
    n = psi.shape[0]
    h2 = h * h
    inv_h2 = 1.0 / h2
    res_max = 0.0

    for it in range(max_iter):
        for color in range(2):
            for j in range(1, n - 1):
                i_start = 1 + ((j + color) & 1)
                for i in range(i_start, n - 1, 2):
                    rhs = 0.25 * (
                        psi[j, i + 1]
                        + psi[j, i - 1]
                        + psi[j + 1, i]
                        + psi[j - 1, i]
                        + h2 * omega[j, i]
                    )
                    psi[j, i] = (1.0 - omega_sor) * psi[j, i] + omega_sor * rhs

        if it % 5 == 4 or it == max_iter - 1:
            res_max = 0.0
            for j in range(1, n - 1):
                for i in range(1, n - 1):
                    lap = (
                        psi[j, i + 1]
                        + psi[j, i - 1]
                        + psi[j + 1, i]
                        + psi[j - 1, i]
                        - 4.0 * psi[j, i]
                    ) * inv_h2
                    r = abs(lap + omega[j, i])
                    if r > res_max:
                        res_max = r
            if res_max < tol:
                return res_max

    return res_max


@njit(cache=True)
def _actualizar_velocidades(
    psi: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    h: float,
    u_lid: float,
) -> None:
    """Calcula velocidades (u, v) a partir de psi e impone condiciones de frontera.

    Parámetros:
        psi: Función de corriente [j, i] (m^2/s).
        u: Velocidad horizontal [j, i] (m/s), actualizada in-place.
        v: Velocidad vertical [j, i] (m/s), actualizada in-place.
        h: Espaciado de malla (m).
        u_lid: Velocidad horizontal de la tapa superior en j = n - 1 (m/s).

    Devuelve:
        Nada; modifica u y v in-place.

    Notas no obvias:
        Usa diferencias centradas de segundo orden u = dpsi/dy, v = -dpsi/dx en el
        interior. Combinado con psi = 0 en todas las paredes, garantiza
        divergencia discreta idénticamente nula en todo el interior. Las
        esquinas superiores (j = n - 1, i = 0 y i = n - 1) pertenecen a las
        paredes laterales fijas (u = 0, esquema no-leaky).
    """
    n = psi.shape[0]
    inv_2h = 0.5 / h

    for j in range(1, n - 1):
        for i in range(1, n - 1):
            u[j, i] = (psi[j + 1, i] - psi[j - 1, i]) * inv_2h
            v[j, i] = -(psi[j, i + 1] - psi[j, i - 1]) * inv_2h

    for k in range(n):
        u[0, k] = 0.0
        v[0, k] = 0.0
        u[n - 1, k] = u_lid
        v[n - 1, k] = 0.0
        u[k, 0] = 0.0
        v[k, 0] = 0.0
        u[k, n - 1] = 0.0
        v[k, n - 1] = 0.0


@njit(cache=True)
def _aplicar_bc_vorticidad_thom(
    omega: np.ndarray,
    psi: np.ndarray,
    h: float,
    u_lid: float,
) -> None:
    """Aplica la condición de frontera de Thom de primer orden para la vorticidad.

    Parámetros:
        omega: Vorticidad [j, i] (1/s), modificada en los 4 bordes.
        psi: Función de corriente [j, i] (m^2/s), con psi = 0 en paredes.
        h: Espaciado de malla (m).
        u_lid: Velocidad de la tapa superior en dirección +x (m/s).

    Devuelve:
        Nada; actualiza los bordes de omega in-place.

    Notas no obvias:
        En la tapa superior (j = n - 1), u = dpsi/dy = u_lid implica que
        omega_{n-1, i} = -2 * (psi_{n-2, i} + h * u_lid) / h^2, negativa (giro
        horario) cuando u_lid > 0.
    """
    n = omega.shape[0]
    coef = -2.0 / (h * h)

    for i in range(n):
        omega[0, i] = coef * psi[1, i]
        omega[n - 1, i] = coef * (psi[n - 2, i] + h * u_lid)

    for j in range(1, n - 1):
        omega[j, 0] = coef * psi[j, 1]
        omega[j, n - 1] = coef * psi[j, n - 2]


@njit(cache=True)
def _paso_vorticidad_upwind2(
    omega: np.ndarray,
    omega_next: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    h: float,
    dt: float,
    nu: float,
) -> tuple[float, float]:
    """Avanza un paso temporal explícito de la ecuación de transporte de vorticidad.

    Parámetros:
        omega: Campo de vorticidad actual [j, i] (1/s).
        omega_next: Arreglo destino [j, i] (1/s) para el paso n+1 en el interior.
        u: Velocidad horizontal [j, i] (m/s).
        v: Velocidad vertical [j, i] (m/s).
        h: Espaciado espacial (m).
        dt: Paso temporal (s).
        nu: Viscosidad cinemática (m^2/s).

    Devuelve:
        Tupla (norma_diff2, norma_val2) con las sumas de cuadrados del incremento y
        del campo actualizado para calcular el residuo relativo por segundo.

    Notas no obvias:
        Usa upwind de segundo orden (SOU) en nodos interiores con estencil de
        dos vecinos disponibles y upwind de primer orden en el anillo adyacente
        a las paredes, evitando oscilaciones dispersivas a Re = 1000.
    """
    n = omega.shape[0]
    inv_h = 1.0 / h
    inv_2h = 0.5 / h
    inv_h2 = 1.0 / (h * h)
    norm_diff2 = 0.0
    norm_val2 = 0.0

    for j in range(1, n - 1):
        for i in range(1, n - 1):
            u_ij = u[j, i]
            v_ij = v[j, i]

            if u_ij >= 0.0:
                if i >= 2:
                    dwdx = (3.0 * omega[j, i] - 4.0 * omega[j, i - 1] + omega[j, i - 2]) * inv_2h
                else:
                    dwdx = (omega[j, i] - omega[j, i - 1]) * inv_h
            else:
                if i <= n - 3:
                    dwdx = (-3.0 * omega[j, i] + 4.0 * omega[j, i + 1] - omega[j, i + 2]) * inv_2h
                else:
                    dwdx = (omega[j, i + 1] - omega[j, i]) * inv_h

            if v_ij >= 0.0:
                if j >= 2:
                    dwdy = (3.0 * omega[j, i] - 4.0 * omega[j - 1, i] + omega[j - 2, i]) * inv_2h
                else:
                    dwdy = (omega[j, i] - omega[j - 1, i]) * inv_h
            else:
                if j <= n - 3:
                    dwdy = (-3.0 * omega[j, i] + 4.0 * omega[j + 1, i] - omega[j + 2, i]) * inv_2h
                else:
                    dwdy = (omega[j + 1, i] - omega[j, i]) * inv_h

            lap_w = (
                omega[j, i + 1]
                + omega[j, i - 1]
                + omega[j + 1, i]
                + omega[j - 1, i]
                - 4.0 * omega[j, i]
            ) * inv_h2

            dw = -(u_ij * dwdx + v_ij * dwdy)
            dw += nu * lap_w
            nuevo = omega[j, i] + dt * dw
            omega_next[j, i] = nuevo

            diff = nuevo - omega[j, i]
            norm_diff2 += diff * diff
            norm_val2 += nuevo * nuevo

    return norm_diff2, norm_val2


def medir_centro_vortice(
    psi: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    lado: float,
) -> tuple[float, float, float, float]:
    """Localiza el centro del vórtice primario con interpolación parabólica sub-malla.

    Parámetros:
        psi: Campo 2D [j, i] de función de corriente (m^2/s).
        x: Coordenadas 1D en x (m).
        y: Coordenadas 1D en y (m).
        lado: Longitud de la cavidad L (m).

    Devuelve:
        Tupla (x_norm, y_norm, psi_max_abs, psi_centro) con las coordenadas
        normalizadas x/L, y/L, el máximo |psi| interpolado y su valor con signo.

    Notas no obvias:
        Con tapa moviéndose en +x, el vórtice primario gira en sentido horario
        y posee psi < 0 en su centro, correspondiendo al mínimo de psi.
    """
    interior = psi[1:-1, 1:-1]
    idx_flat = int(np.argmax(np.abs(interior)))
    j_rel, i_rel = np.unravel_index(idx_flat, interior.shape)
    j0 = int(j_rel) + 1
    i0 = int(i_rel) + 1
    h = float(x[1] - x[0])

    dx_sub = 0.0
    denom_x = psi[j0, i0 - 1] - 2.0 * psi[j0, i0] + psi[j0, i0 + 1]
    if abs(denom_x) > 1e-15:
        dx_sub = 0.5 * (psi[j0, i0 - 1] - psi[j0, i0 + 1]) / denom_x
        dx_sub = float(np.clip(dx_sub, -0.5, 0.5))

    dy_sub = 0.0
    denom_y = psi[j0 - 1, i0] - 2.0 * psi[j0, i0] + psi[j0 + 1, i0]
    if abs(denom_y) > 1e-15:
        dy_sub = 0.5 * (psi[j0 - 1, i0] - psi[j0 + 1, i0]) / denom_y
        dy_sub = float(np.clip(dy_sub, -0.5, 0.5))

    xc = float(x[i0]) + dx_sub * h
    yc = float(y[j0]) + dy_sub * h

    psi_val = float(psi[j0, i0])
    if abs(denom_x) > 1e-15:
        psi_val -= 0.125 * ((psi[j0, i0 + 1] - psi[j0, i0 - 1]) ** 2) / denom_x
    if abs(denom_y) > 1e-15:
        psi_val -= 0.125 * ((psi[j0 + 1, i0] - psi[j0 - 1, i0]) ** 2) / denom_y

    return xc / lado, yc / lado, abs(psi_val), psi_val


def calcular_divergencia_interior(u: np.ndarray, v: np.ndarray, h: float) -> np.ndarray:
    """Calcula la divergencia discreta du/dx + dv/dy en los nodos interiores.

    Parámetros:
        u: Campo de velocidad horizontal [j, i] (m/s).
        v: Campo de velocidad vertical [j, i] (m/s).
        h: Espaciado espacial uniforme (m).

    Devuelve:
        Arreglo 2D de forma (n - 2, n - 2) con du/dx + dv/dy (1/s).

    Notas no obvias:
        Usa diferencias centradas de segundo orden sobre todos los nodos
        interiores (1 <= i, j <= n - 2).
    """
    dudx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * h)
    dvdy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2.0 * h)
    return dudx + dvdy


def simular_cavidad(
    re: float,
    n: int = 129,
    lado: float = 1.0,
    u_lid: float = 1.0,
    dt: float | None = None,
    t_max: float = 100.0,
    tol_estacionario: float = 1e-6,
    t_min: float = 5.0,
    guardar_snapshots_cada_s: float | None = None,
) -> ResultadosSimulacion:
    """Ejecuta la simulación 2D de la cavidad con tapa móvil hasta estado estacionario.

    Parámetros:
        re: Número de Reynolds objetivo (adimensional, > 0).
        n: Número de nodos por lado de la malla cuadrada (por defecto 129).
        lado: Longitud L de la cavidad cuadrada (m, por defecto 1.00 m).
        u_lid: Velocidad tangencial de la tapa superior hacia +x (m/s, por defecto 1.00).
        dt: Paso temporal (s). Si es None, se calcula garantizando CFL <= 0.25 y
            estabilidad difusiva nu * dt / h^2 <= 0.16.
        t_max: Tiempo físico máximo de integración (s).
        tol_estacionario: Umbral sobre el cambio relativo por segundo de omega y psi (1/s).
        t_min: Tiempo físico mínimo antes de permitir paro por convergencia (s).
        guardar_snapshots_cada_s: Intervalo físico (s) para guardar instantáneas para
            renderizado; si es None, no almacena serie temporal.

    Devuelve:
        Objeto ResultadosSimulacion con campos finales, métricas físicas medidas y,
        si se solicitó, arreglos de instantáneas temporales.

    Notas no obvias:
        - La viscosidad cinemática se define exactamente como nu = u_lid * lado / re.
        - Si n - 1 es potencia de 2 (p. ej. 129) usa multigrid geométrico en V;
          en otro caso cae a SOR rojo-negro.
    """
    if re <= 0.0 or n < 17 or lado <= 0.0:
        raise ValueError("Parámetros físicos o de malla fuera de rango válido.")

    t_wall_ini = time.perf_counter()
    nu = (u_lid * lado) / float(re)
    h = lado / float(n - 1)

    if dt is None:
        dt_cfl = 0.25 * h / max(abs(u_lid), 1e-12)
        dt_dif = 0.16 * (h * h) / max(nu, 1e-12)
        dt = min(dt_cfl, dt_dif)

    ns, offsets, hs, total_size = _preparar_niveles_multigrid(n, h)
    usar_multigrid = ns.shape[0] >= 3 and ns[-1] == 3
    if usar_multigrid:
        u_buf = np.zeros(total_size, dtype=np.float64)
        f_buf = np.zeros(total_size, dtype=np.float64)
        res_buf = np.zeros(total_size, dtype=np.float64)
    omega_sor = 2.0 / (1.0 + np.sin(np.pi / float(n - 1)))

    x = np.linspace(0.0, lado, n, dtype=np.float64)
    y = np.linspace(0.0, lado, n, dtype=np.float64)

    psi = np.zeros((n, n), dtype=np.float64)
    psi_prev = np.zeros((n, n), dtype=np.float64)
    omega = np.zeros((n, n), dtype=np.float64)
    omega_next = np.zeros((n, n), dtype=np.float64)
    u = np.zeros((n, n), dtype=np.float64)
    v = np.zeros((n, n), dtype=np.float64)

    _actualizar_velocidades(psi, u, v, h, u_lid)
    _aplicar_bc_vorticidad_thom(omega, psi, h, u_lid)

    max_pasos = int(np.ceil(t_max / dt))
    check_cada = max(1, int(round(0.25 / dt)))

    snap_t_list: list[float] = []
    snap_u_list: list[np.ndarray] = []
    snap_v_list: list[np.ndarray] = []
    snap_psi_list: list[np.ndarray] = []
    prox_snap_t = 0.0

    if guardar_snapshots_cada_s is not None and guardar_snapshots_cada_s > 0.0:
        snap_t_list.append(0.0)
        snap_u_list.append(u.copy())
        snap_v_list.append(v.copy())
        snap_psi_list.append(psi.copy())
        prox_snap_t = guardar_snapshots_cada_s

    res_omega = np.inf
    res_psi = np.inf
    res_poisson = 0.0
    convergido = False
    paso_final = 0
    tiempo_actual = 0.0

    for paso in range(1, max_pasos + 1):
        norm_diff2, norm_val2 = _paso_vorticidad_upwind2(
            omega, omega_next, u, v, h, dt, nu
        )
        omega, omega_next = omega_next, omega

        np.copyto(psi_prev, psi)
        if usar_multigrid:
            res_poisson = _resolver_poisson_multigrid(
                psi, omega, u_buf, f_buf, res_buf, ns, offsets, hs, tol=1e-7, max_ciclos=15
            )
        else:
            res_poisson = _resolver_poisson_rb_sor(
                psi, omega, h, omega_sor, tol=1e-7, max_iter=350
            )

        _aplicar_bc_vorticidad_thom(omega, psi, h, u_lid)
        _actualizar_velocidades(psi, u, v, h, u_lid)

        tiempo_actual = paso * dt
        paso_final = paso

        if (
            guardar_snapshots_cada_s is not None
            and guardar_snapshots_cada_s > 0.0
            and tiempo_actual + 1e-12 >= prox_snap_t
        ):
            snap_t_list.append(tiempo_actual)
            snap_u_list.append(u.copy())
            snap_v_list.append(v.copy())
            snap_psi_list.append(psi.copy())
            prox_snap_t += guardar_snapshots_cada_s

        if paso % check_cada == 0 or paso == max_pasos:
            res_omega = float(np.sqrt(norm_diff2 / max(norm_val2, 1e-30)) / dt)
            psi_max_now = float(np.max(np.abs(psi[1:-1, 1:-1])))
            res_psi = float(
                np.max(np.abs(psi[1:-1, 1:-1] - psi_prev[1:-1, 1:-1]))
                / (dt * max(psi_max_now, 1e-30))
            )
            if (
                tiempo_actual >= t_min
                and res_omega < tol_estacionario
                and res_psi < tol_estacionario
            ):
                convergido = True
                break

    if guardar_snapshots_cada_s is not None and guardar_snapshots_cada_s > 0.0:
        if len(snap_t_list) == 0 or abs(snap_t_list[-1] - tiempo_actual) > 1e-9:
            snap_t_list.append(tiempo_actual)
            snap_u_list.append(u.copy())
            snap_v_list.append(v.copy())
            snap_psi_list.append(psi.copy())

    vx, vy, psi_max_abs, psi_centro = medir_centro_vortice(psi, x, y, lado)
    rapidez_interior = np.hypot(u[1:-1, 1:-1], v[1:-1, 1:-1])
    vel_max_interior = float(np.max(rapidez_interior))
    omega_max_abs_interior = float(np.max(np.abs(omega[1:-1, 1:-1])))
    omega_max_abs_total = float(np.max(np.abs(omega)))
    rapidez_total2 = u * u + v * v
    energia_cinetica_media = float(0.5 * np.mean(rapidez_total2))
    div_interior = calcular_divergencia_interior(u, v, h)
    divergencia_max = float(np.max(np.abs(div_interior)))
    cfl_max = float(max(abs(u_lid), vel_max_interior) * dt / h)
    numero_difusivo = float(nu * dt / (h * h))
    duracion_wall = time.perf_counter() - t_wall_ini

    return ResultadosSimulacion(
        re=float(re),
        nu=nu,
        u_lid=float(u_lid),
        lado=float(lado),
        n=n,
        h=h,
        dt=dt,
        tiempo_simulado=tiempo_actual,
        pasos=paso_final,
        convergido=convergido,
        residuo_final_omega=res_omega,
        residuo_final_psi=res_psi,
        residuo_poisson=res_poisson,
        vortice_x=vx,
        vortice_y=vy,
        psi_max_abs=psi_max_abs,
        psi_en_centro=psi_centro,
        vel_max_interior=vel_max_interior,
        omega_max_abs_interior=omega_max_abs_interior,
        omega_max_abs_total=omega_max_abs_total,
        energia_cinetica_media=energia_cinetica_media,
        divergencia_max=divergencia_max,
        cfl_max=cfl_max,
        numero_difusivo=numero_difusivo,
        duracion_wall_s=duracion_wall,
        x=x,
        y=y,
        u=u,
        v=v,
        psi=psi,
        omega=omega,
        snapshots_t=np.asarray(snap_t_list, dtype=np.float64) if snap_t_list else None,
        snapshots_u=np.stack(snap_u_list, axis=0) if snap_u_list else None,
        snapshots_v=np.stack(snap_v_list, axis=0) if snap_v_list else None,
        snapshots_psi=np.stack(snap_psi_list, axis=0) if snap_psi_list else None,
    )
