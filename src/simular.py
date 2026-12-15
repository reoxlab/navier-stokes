"""
Ejecutor principal de las simulaciones Navier-Stokes 2D para Re = 100 y Re = 1000.

Ejecuta el solver en malla 129x129, mide las métricas físicas solicitadas y
guarda campos finales, series temporales e informe JSON en el directorio data/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from src.solver import ResultadosSimulacion, simular_cavidad


def _resumen_dict(res: ResultadosSimulacion) -> dict[str, float | int | bool]:
    """Extrae un diccionario serializable con todas las métricas medidas.

    Parámetros:
        res: Objeto ResultadosSimulacion devuelto por simular_cavidad.

    Devuelve:
        Diccionario con escalares en unidades SI y métricas de convergencia.

    Notas no obvias:
        Incluye la distancia euclidiana del vórtice primario al centro geométrico
        de la cavidad (0,50; 0,50) y el máximo positivo de psi para los
        remolinos secundarios de esquina.
    """
    dist_centro = math.hypot(res.vortice_x - 0.5, res.vortice_y - 0.5)
    return {
        "re_objetivo": res.re,
        "re_calculado": (res.u_lid * res.lado) / res.nu,
        "nu_m2_s": res.nu,
        "u_lid_m_s": res.u_lid,
        "lado_m": res.lado,
        "malla_n": res.n,
        "h_m": res.h,
        "dt_s": res.dt,
        "tiempo_simulado_s": res.tiempo_simulado,
        "pasos": res.pasos,
        "convergido": res.convergido,
        "residuo_final_omega_1_s": res.residuo_final_omega,
        "residuo_final_psi_1_s": res.residuo_final_psi,
        "residuo_poisson_1_s": res.residuo_poisson,
        "vortice_x_L": res.vortice_x,
        "vortice_y_L": res.vortice_y,
        "distancia_al_centro_L": dist_centro,
        "psi_max_abs_m2_s": res.psi_max_abs,
        "psi_en_centro_m2_s": res.psi_en_centro,
        "psi_max_positivo_m2_s": float(np.max(res.psi)),
        "vel_max_interior_m_s": res.vel_max_interior,
        "omega_max_abs_interior_1_s": res.omega_max_abs_interior,
        "omega_max_abs_total_1_s": res.omega_max_abs_total,
        "energia_cinetica_media_m2_s2": res.energia_cinetica_media,
        "divergencia_max_1_s": res.divergencia_max,
        "cfl_max": res.cfl_max,
        "numero_difusivo": res.numero_difusivo,
        "duracion_wall_s": res.duracion_wall_s,
    }


def ejecutar_simulaciones_y_guardar(
    directorio_salida: str | Path = "data",
    n: int = 129,
) -> dict[str, dict[str, float | int | bool]]:
    """Corre Re=100 y Re=1000 con instantáneas y las guarda en disco.

    Parámetros:
        directorio_salida: Carpeta destino para simulaciones_129.npz y metricas.json.
        n: Resolución de la malla cuadrada (por defecto 129).

    Devuelve:
        Diccionario con claves 'Re100' y 'Re1000' y sus métricas medidas.

    Notas no obvias:
        Guarda instantáneas cada 0,25 s físicos para animar la evolución real
        en el vídeo 9:16 sin recalcular las corridas en cada iteración de render.
    """
    out_dir = Path(directorio_salida)
    out_dir.mkdir(parents=True, exist_ok=True)

    r100 = simular_cavidad(
        re=100.0,
        n=n,
        lado=1.0,
        u_lid=1.0,
        t_max=100.0,
        tol_estacionario=1e-6,
        guardar_snapshots_cada_s=0.25,
    )
    r1000 = simular_cavidad(
        re=1000.0,
        n=n,
        lado=1.0,
        u_lid=1.0,
        t_max=100.0,
        tol_estacionario=1e-6,
        guardar_snapshots_cada_s=0.25,
    )

    metricas = {
        "Re100": _resumen_dict(r100),
        "Re1000": _resumen_dict(r1000),
    }

    np.savez_compressed(
        out_dir / f"simulaciones_{n}.npz",
        x=r100.x,
        y=r100.y,
        u_100=r100.u,
        v_100=r100.v,
        psi_100=r100.psi,
        omega_100=r100.omega,
        snap_t_100=r100.snapshots_t,
        snap_u_100=r100.snapshots_u,
        snap_v_100=r100.snapshots_v,
        snap_psi_100=r100.snapshots_psi,
        u_1000=r1000.u,
        v_1000=r1000.v,
        psi_1000=r1000.psi,
        omega_1000=r1000.omega,
        snap_t_1000=r1000.snapshots_t,
        snap_u_1000=r1000.snapshots_u,
        snap_v_1000=r1000.snapshots_v,
        snap_psi_1000=r1000.snapshots_psi,
    )

    with (out_dir / "metricas.json").open("w", encoding="utf-8") as fh:
        json.dump(metricas, fh, indent=2, ensure_ascii=False)

    return metricas


def main() -> None:
    """Punto de entrada CLI para ejecutar las simulaciones e imprimir métricas.

    Parámetros:
        Ninguno.

    Devuelve:
        Nada; imprime en stdout el resumen JSON de ambos casos.

    Notas no obvias:
        Invocar como `python3 -m src.simular` desde la raíz del repositorio.
    """
    metricas = ejecutar_simulaciones_y_guardar()
    print(json.dumps(metricas, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
