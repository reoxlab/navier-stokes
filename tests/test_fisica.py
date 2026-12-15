"""
Pruebas de física básica y verificación numérica del solver Navier-Stokes 2D.

Verifica condiciones de frontera, incompresibilidad, número de Reynolds,
sentido de rotación del vórtice primario, tendencia física con Re, ausencia
de NaN/inf y positividad/acotamiento de la energía cinética media.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from src.solver import (
    ResultadosSimulacion,
    calcular_divergencia_interior,
    simular_cavidad,
)


@pytest.fixture(scope="module")
def simulaciones_referencia() -> tuple[ResultadosSimulacion, ResultadosSimulacion]:
    """Ejecuta los dos casos principales (Re=100 y Re=1000) en malla 129x129.

    Parámetros:
        Ninguno.

    Devuelve:
        Tupla (res_100, res_1000) con los resultados convergidos en el SI.

    Notas no obvias:
        Se usa alcance de módulo para evitar recalcular las dos mallas completas
        en cada función de prueba manteniendo la verificación sobre la malla
        real de producción (129x129, L=1,00 m, U=1,00 m/s).
    """
    res_100 = simular_cavidad(
        re=100.0, n=129, lado=1.0, u_lid=1.0, t_max=100.0, tol_estacionario=1e-6
    )
    res_1000 = simular_cavidad(
        re=1000.0, n=129, lado=1.0, u_lid=1.0, t_max=100.0, tol_estacionario=1e-6
    )
    return res_100, res_1000


def test_condiciones_frontera(
    simulaciones_referencia: tuple[ResultadosSimulacion, ResultadosSimulacion],
) -> None:
    """Comprueba u=U en la tapa superior, u=v=0 en paredes fijas y psi=0 en bordes.

    Parámetros:
        simulaciones_referencia: Fixture con (res_100, res_1000).

    Devuelve:
        Nada; falla si alguna condición de frontera se desvía de la tolerancia.

    Notas no obvias:
        En las esquinas superiores (j=n-1, i=0 y i=n-1) prevalece el no
        deslizamiento de las paredes laterales (u=0, convención no-leaky),
        mientras que la tapa impone u=U en 1 <= i <= n-2.
    """
    for res in simulaciones_referencia:
        # Tapa móvil (j = n - 1, nodos interiores de la tapa): u = U, v = 0
        assert np.allclose(res.u[-1, 1:-1], res.u_lid, atol=1e-14)
        assert np.allclose(res.v[-1, :], 0.0, atol=1e-14)

        # Pared inferior (j = 0): u = v = 0
        assert np.allclose(res.u[0, :], 0.0, atol=1e-14)
        assert np.allclose(res.v[0, :], 0.0, atol=1e-14)

        # Paredes laterales completas (incluidas esquinas): u = v = 0
        assert np.allclose(res.u[:, 0], 0.0, atol=1e-14)
        assert np.allclose(res.v[:, 0], 0.0, atol=1e-14)
        assert np.allclose(res.u[:, -1], 0.0, atol=1e-14)
        assert np.allclose(res.v[:, -1], 0.0, atol=1e-14)

        # Función de corriente nula en todo el contorno
        assert np.allclose(res.psi[0, :], 0.0, atol=1e-14)
        assert np.allclose(res.psi[-1, :], 0.0, atol=1e-14)
        assert np.allclose(res.psi[:, 0], 0.0, atol=1e-14)
        assert np.allclose(res.psi[:, -1], 0.0, atol=1e-14)


def test_incompresibilidad(
    simulaciones_referencia: tuple[ResultadosSimulacion, ResultadosSimulacion],
) -> None:
    """Verifica que la divergencia discreta máxima esté bajo tolerancia justificada.

    Parámetros:
        simulaciones_referencia: Fixture con (res_100, res_1000).

    Devuelve:
        Nada; valida divergencia < 1e-11 1/s en todo el interior.

    Notas no obvias:
        Con diferencias centradas u = dpsi/dy y v = -dpsi/dx más psi = 0 en los
        cuatro bordes, la divergencia discreta se cancela analíticamente hasta
        error de redondeo IEEE-754 (~1e-14 1/s); 1e-11 1/s da margen holgado
        frente a cancelaciones en coma flotante manteniendo rigor estricto.
    """
    tolerancia_div = 1e-11
    for res in simulaciones_referencia:
        div = calcular_divergencia_interior(res.u, res.v, res.h)
        max_div = float(np.max(np.abs(div)))
        assert max_div < tolerancia_div
        assert res.divergencia_max < tolerancia_div


def test_reynolds_calculado(
    simulaciones_referencia: tuple[ResultadosSimulacion, ResultadosSimulacion],
) -> None:
    """Valida que Re = U * L / nu coincida con 100 y 1000 respectivamente.

    Parámetros:
        simulaciones_referencia: Fixture con (res_100, res_1000).

    Devuelve:
        Nada; comprueba relación exacta entre U, L, nu y Re.

    Notas no obvias:
        Re se recalcula directamente a partir de u_lid, lado y nu reportados.
    """
    res_100, res_1000 = simulaciones_referencia
    re_calc_100 = (res_100.u_lid * res_100.lado) / res_100.nu
    re_calc_1000 = (res_1000.u_lid * res_1000.lado) / res_1000.nu

    assert math.isclose(re_calc_100, 100.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(re_calc_1000, 1000.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res_100.nu, 0.01, rel_tol=1e-12)
    assert math.isclose(res_1000.nu, 0.001, rel_tol=1e-12)


def test_sentido_giro_y_ubicacion_vortice_primario(
    simulaciones_referencia: tuple[ResultadosSimulacion, ResultadosSimulacion],
) -> None:
    """Verifica que el vórtice primario sea horario y esté dentro de la cavidad.

    Parámetros:
        simulaciones_referencia: Fixture con (res_100, res_1000).

    Devuelve:
        Nada; comprueba signo de psi/omega, circulación local y límites (0, 1).

    Notas no obvias:
        Con la tapa moviéndose hacia +x (U > 0), un vórtice horario tiene psi < 0
        y omega < 0 en su centro, con v < 0 a su derecha y v > 0 a su izquierda.
    """
    for res in simulaciones_referencia:
        assert 0.1 < res.vortice_x < 0.9
        assert 0.1 < res.vortice_y < 0.9
        assert res.psi_en_centro < 0.0
        assert res.psi_max_abs > 0.05

        i_c = int(round(res.vortice_x * (res.n - 1)))
        j_c = int(round(res.vortice_y * (res.n - 1)))

        # Vorticidad negativa en el núcleo (rotación horaria)
        assert res.omega[j_c, i_c] < 0.0

        # Sentido horario alrededor del centro: arriba +x, abajo -x, derecha -y, izquierda +y
        despl = max(4, res.n // 16)
        assert res.u[j_c + despl, i_c] > 0.0
        assert res.u[j_c - despl, i_c] < 0.0
        assert res.v[j_c, i_c + despl] < 0.0
        assert res.v[j_c, i_c - despl] > 0.0


def test_tendencia_reynolds_y_convergencia(
    simulaciones_referencia: tuple[ResultadosSimulacion, ResultadosSimulacion],
) -> None:
    """Confirma que a Re=1000 el vórtice está más cerca del centro que a Re=100.

    Parámetros:
        simulaciones_referencia: Fixture con (res_100, res_1000).

    Devuelve:
        Nada; verifica convergencia a estado estacionario y desplazamiento central.

    Notas no obvias:
        Al aumentar Re, la advección domina sobre la difusión y desplaza el
        núcleo del vórtice desde el cuadrante superior derecho hacia (0,50; 0,50),
        además de intensificar los remolinos secundarios de esquina (psi > 0).
    """
    res_100, res_1000 = simulaciones_referencia

    assert res_100.convergido is True
    assert res_1000.convergido is True
    assert res_100.residuo_final_omega < 1e-6
    assert res_100.residuo_final_psi < 1e-6
    assert res_1000.residuo_final_omega < 1e-6
    assert res_1000.residuo_final_psi < 1e-6
    assert res_100.residuo_poisson < 1e-7
    assert res_1000.residuo_poisson < 1e-7

    dist_100 = math.hypot(res_100.vortice_x - 0.5, res_100.vortice_y - 0.5)
    dist_1000 = math.hypot(res_1000.vortice_x - 0.5, res_1000.vortice_y - 0.5)
    assert dist_1000 < dist_100

    # A Re=1000 la recirculación secundaria de esquina tiene psi positiva medible
    assert float(np.max(res_1000.psi)) > 1e-4


def test_energia_cinetica_y_campos_finitos(
    simulaciones_referencia: tuple[ResultadosSimulacion, ResultadosSimulacion],
) -> None:
    """Asegura energía cinética media finita (>0) y ausencia de NaN o inf.

    Parámetros:
        simulaciones_referencia: Fixture con (res_100, res_1000).

    Devuelve:
        Nada; verifica finitud de todos los arreglos y cotas energéticas.

    Notas no obvias:
        La energía cinética específica media (0,5 * <u^2 + v^2>) debe ser
        estrictamente positiva y menor que 0,5 * U^2 = 0,50 m^2/s^2.
    """
    for res in simulaciones_referencia:
        for campo in (res.u, res.v, res.psi, res.omega):
            assert np.all(np.isfinite(campo))

        assert math.isfinite(res.energia_cinetica_media)
        assert 0.0 < res.energia_cinetica_media < 0.5 * (res.u_lid ** 2)
        assert 0.0 < res.vel_max_interior < res.u_lid
        assert math.isfinite(res.omega_max_abs_interior) and res.omega_max_abs_interior > 0.0


def test_validacion_parametros_solver() -> None:
    """Verifica que simular_cavidad rechace entradas físicas o de malla inválidas.

    Parámetros:
        Ninguno.

    Devuelve:
        Nada; espera ValueError para Re<=0, malla insuficiente o lado<=0.

    Notas no obvias:
        Caso límite de validación de argumentos sin lanzar integración larga.
    """
    with pytest.raises(ValueError):
        simular_cavidad(re=0.0)
    with pytest.raises(ValueError):
        simular_cavidad(re=100.0, n=8)
    with pytest.raises(ValueError):
        simular_cavidad(re=100.0, lado=-1.0)
