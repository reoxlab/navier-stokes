"""
Renderizador de vídeo vertical 9:16 (1080x1920, 30 fps, 45,0 s) para Reox Lab.

Genera el máster `video/navier-stokes-9x16-v100.mp4` con el tema musical
ambiente oficial, la portada `video/navier-stokes-portada.png` y los cinco
fotogramas de control en `video/frames/` a partir de los campos físicos reales
calculados por el solver Python/Numba.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.simular import ejecutar_simulaciones_y_guardar


# Constantes de formato y paleta oficial Reox Lab
ANCHO = 1080
ALTO = 1920
FPS = 30
DURACION_S = 45.0
TOTAL_FRAMES = int(round(FPS * DURACION_S))  # 1350 fotogramas

COLOR_CARBON = (19, 19, 21)      # #131315
COLOR_VINO = (128, 0, 30)        # #80001E
COLOR_DORADO = (204, 167, 87)    # #CCA757
COLOR_BLANCO = (255, 255, 255)
COLOR_MARFIL = (245, 243, 238)
COLOR_GRIS_SUAVE = (184, 179, 168)
COLOR_PANEL_OSCURO = (27, 27, 32)

RUTA_MONTSERRAT = Path("/home/rixuko/.fonts/Montserrat-Variable.ttf")
RUTA_DEJAVU_SANS = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
RUTA_DEJAVU_MONO = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")
RUTA_AUDIO_AMBIENTE = Path(
    "/home/rixuko/musica-reoxlab/reoxlab-tema-ambiente-45s-norm.wav"
)

# Geometría principal dentro de zonas seguras (y en [184, 1590])
CAV_X0 = 100
CAV_Y0 = 478
CAV_SIZE = 880  # Cuadrado 880x880 px -> x in [100, 980], y in [478, 1358]


@dataclass
class FuentesReox:
    """Agrupa las fuentes Montserrat, DejaVu Sans y DejaVu Sans Mono cargadas."""

    header_logo: ImageFont.FreeTypeFont
    badge: ImageFont.FreeTypeFont
    credito: ImageFont.FreeTypeFont
    titulo_62: ImageFont.FreeTypeFont
    titulo_58: ImageFont.FreeTypeFont
    gancho_44: ImageFont.FreeTypeFont
    subtitulo_36: ImageFont.FreeTypeFont
    dato_50: ImageFont.FreeTypeFont
    etiqueta_30: ImageFont.FreeTypeFont
    colorbar_28: ImageFont.FreeTypeFont
    ecuacion_38: ImageFont.FreeTypeFont
    codigo_30: ImageFont.FreeTypeFont
    tarjeta_titulo_72: ImageFont.FreeTypeFont
    tarjeta_sub_46: ImageFont.FreeTypeFont
    tarjeta_handle_52: ImageFont.FreeTypeFont
    fallback_58: ImageFont.FreeTypeFont
    fallback_50: ImageFont.FreeTypeFont
    fallback_36: ImageFont.FreeTypeFont
    fallback_30: ImageFont.FreeTypeFont


def _cargar_montserrat(tamano: int, peso: int) -> ImageFont.FreeTypeFont:
    """Carga Montserrat Variable ajustando el eje numérico de peso tipográfico.

    Parámetros:
        tamano: Tamaño en píxeles.
        peso: Peso tipográfico en [100, 900] (p. ej. 500, 600, 700).

    Devuelve:
        Instancia ImageFont.FreeTypeFont lista para usar con Pillow.

    Notas no obvias:
        Montserrat Variable no contiene glifos griegos ni nabla, por lo que los
        caracteres especiales matemáticos usan respaldo explícito en DejaVu.
    """
    fuente = ImageFont.truetype(str(RUTA_MONTSERRAT), tamano)
    fuente.set_variation_by_axes([peso])
    return fuente


def cargar_fuentes() -> FuentesReox:
    """Inicializa todas las fuentes tipográficas requeridas para el vídeo 1080p.

    Parámetros:
        Ninguno.

    Devuelve:
        Objeto FuentesReox con todos los tamaños dentro de los rangos de SPEC.md.

    Notas no obvias:
        Usa DejaVu Sans Mono únicamente para el bloque de código de 20-24 s.
    """
    return FuentesReox(
        header_logo=_cargar_montserrat(42, 800),
        badge=_cargar_montserrat(34, 700),
        credito=_cargar_montserrat(36, 600),
        titulo_62=_cargar_montserrat(62, 800),
        titulo_58=_cargar_montserrat(58, 800),
        gancho_44=_cargar_montserrat(44, 800),
        subtitulo_36=_cargar_montserrat(36, 500),
        dato_50=_cargar_montserrat(50, 700),
        etiqueta_30=_cargar_montserrat(30, 700),
        colorbar_28=_cargar_montserrat(28, 600),
        ecuacion_38=ImageFont.truetype(str(RUTA_DEJAVU_SANS), 38),
        codigo_30=ImageFont.truetype(str(RUTA_DEJAVU_MONO), 30),
        tarjeta_titulo_72=_cargar_montserrat(72, 800),
        tarjeta_sub_46=_cargar_montserrat(46, 600),
        tarjeta_handle_52=_cargar_montserrat(52, 700),
        fallback_58=ImageFont.truetype(str(RUTA_DEJAVU_SANS), 58),
        fallback_50=ImageFont.truetype(str(RUTA_DEJAVU_SANS), 50),
        fallback_36=ImageFont.truetype(str(RUTA_DEJAVU_SANS), 36),
        fallback_30=ImageFont.truetype(str(RUTA_DEJAVU_SANS), 30),
    )


# Mapa de caracteres reales de Montserrat para fallback automático
from fontTools.ttLib import TTFont

_CMAP_MONTSERRAT = set(TTFont(str(RUTA_MONTSERRAT)).getBestCmap().keys())


def _es_glifo_matematico(ch: str) -> bool:
    """Determina si un carácter requiere fuente de respaldo DejaVu Sans.

    Parámetros:
        ch: Carácter individual Unicode.

    Devuelve:
        True si el código Unicode no existe en Montserrat Variable.

    Notas no obvias:
        Cubre automáticamente glifos griegos, nabla y superíndices como ⁻ o ¹.
    """
    return ord(ch) not in _CMAP_MONTSERRAT


def _medir_texto_con_respaldo(
    draw: ImageDraw.ImageDraw,
    texto: str,
    fuente_main: ImageFont.FreeTypeFont,
    fuente_fb: ImageFont.FreeTypeFont,
) -> tuple[float, float]:
    """Mide ancho total y altura aproximada de un texto mixto Montserrat/DejaVu.

    Parámetros:
        draw: Contexto ImageDraw de Pillow.
        texto: Cadena a medir.
        fuente_main: Fuente principal Montserrat.
        fuente_fb: Fuente de respaldo DejaVu Sans para glifos faltantes.

    Devuelve:
        Tupla (ancho_px, alto_px).

    Notas no obvias:
        Suma los avances horizontales reales por corrida de fuente.
    """
    ancho = 0.0
    alto = 0.0
    for ch in texto:
        f = fuente_fb if _es_glifo_matematico(ch) else fuente_main
        ancho += draw.textlength(ch, font=f)
        bb = f.getbbox(ch)
        alto = max(alto, float(bb[3] - bb[1]))
    return ancho, alto


def dibujar_texto_mixto(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    texto: str,
    fuente_main: ImageFont.FreeTypeFont,
    fuente_fb: ImageFont.FreeTypeFont,
    relleno: tuple[int, int, int] | tuple[int, int, int, int],
    alinear: str = "center",
) -> None:
    """Dibuja texto en Montserrat sustituyendo glifos ausentes con DejaVu Sans.

    Parámetros:
        draw: Contexto ImageDraw de Pillow.
        xy: Coordenada (x, y) de anclaje superior (center, left o right).
        texto: Cadena de texto en español.
        fuente_main: Fuente Montserrat.
        fuente_fb: Fuente DejaVu Sans del mismo tamaño.
        relleno: Color RGB o RGBA.
        alinear: 'center', 'left' o 'right'.

    Devuelve:
        Nada; dibuja directamente sobre el lienzo.

    Notas no obvias:
        Alinea las líneas base usando la métrica `getmetrics()` de ambas fuentes.
    """
    ancho_total, _ = _medir_texto_con_respaldo(draw, texto, fuente_main, fuente_fb)
    if alinear == "center":
        cur_x = xy[0] - 0.5 * ancho_total
    elif alinear == "right":
        cur_x = xy[0] - ancho_total
    else:
        cur_x = xy[0]

    asc_main, _ = fuente_main.getmetrics()
    asc_fb, _ = fuente_fb.getmetrics()
    base_y = xy[1]

    i = 0
    while i < len(texto):
        usar_fb = _es_glifo_matematico(texto[i])
        j = i + 1
        while j < len(texto) and _es_glifo_matematico(texto[j]) == usar_fb:
            j += 1
        segmento = texto[i:j]
        f = fuente_fb if usar_fb else fuente_main
        dy = (asc_main - asc_fb) if usar_fb else 0
        draw.text((cur_x, base_y + dy), segmento, font=f, fill=relleno)
        cur_x += draw.textlength(segmento, font=f)
        i = j


def construir_paleta_reox_lut() -> np.ndarray:
    """Construye una tabla RGB de 256 entradas alineada con la paleta Reox Lab.

    Parámetros:
        Ninguno.

    Devuelve:
        Arreglo uint8 de forma (256, 3) para mapear rapidez normalizada [0, 1].

    Notas no obvias:
        Progresa monotónicamente en luminancia desde carbón oscuro (#17171D) ->
        vino profundo (#4E081B) -> vino Reox (#80001E) -> bronce (#C47F38) ->
        dorado Reox (#CCA757) -> marfil luminoso (#FFF1CC).
    """
    puntos = np.array([0.0, 0.22, 0.45, 0.70, 0.86, 1.0], dtype=np.float64)
    colores = np.array(
        [
            [23, 23, 29],
            [78, 8, 27],
            [128, 0, 30],
            [196, 127, 56],
            [204, 167, 87],
            [255, 241, 204],
        ],
        dtype=np.float64,
    )
    t = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.round(np.interp(t, puntos, colores[:, c])), 0, 255).astype(
            np.uint8
        )
    return lut


def cargar_logo_circular(ruta_logo: Path, tamano: int) -> Image.Image:
    """Carga el logo v2, recorta margen oscuro y lo enmarca en aro dorado.

    Parámetros:
        ruta_logo: Ruta al archivo PNG del logo v2.
        tamano: Diámetro final en píxeles.

    Devuelve:
        Imagen RGBA de tamaño (tamano, tamano) lista para pegar con alfa.

    Notas no obvias:
        Recortar el 12 % exterior del activo original 1600x1600 hace que el
        circuito dorado 'R' se lea nítido incluso a 74 px en cabecera.
    """
    orig = Image.open(ruta_logo).convert("RGBA")
    w_o, h_o = orig.size
    rec = int(0.12 * min(w_o, h_o))
    orig = orig.crop((rec, rec, w_o - rec, h_o - rec))
    logo = orig.resize((tamano, tamano), Image.Resampling.LANCZOS)
    mascara = Image.new("L", (tamano, tamano), 0)
    mdraw = ImageDraw.Draw(mascara)
    margen = max(2, tamano // 32)
    mdraw.ellipse(
        (margen, margen, tamano - 1 - margen, tamano - 1 - margen), fill=255
    )
    salida = Image.new("RGBA", (tamano, tamano), (0, 0, 0, 0))
    salida.paste(logo, (0, 0), mascara)

    bdraw = ImageDraw.Draw(salida)
    grosor = max(2, tamano // 26)
    bdraw.ellipse(
        (margen, margen, tamano - 1 - margen, tamano - 1 - margen),
        outline=COLOR_DORADO + (255,),
        width=grosor,
    )
    return salida


def renderizar_fondo_cavidad(
    u: np.ndarray,
    v: np.ndarray,
    psi: np.ndarray,
    lut: np.ndarray,
    tamano_px: int = CAV_SIZE,
) -> Image.Image:
    """Genera la imagen RGB del campo de rapidez con líneas de corriente psi.

    Parámetros:
        u: Campo de velocidad horizontal [j, i] (m/s).
        v: Campo de velocidad vertical [j, i] (m/s).
        psi: Campo de función de corriente [j, i] (m^2/s).
        lut: Tabla de color RGB (256, 3) para escala común [0,00; 1,00] m/s.
        tamano_px: Resolución cuadrada de salida en píxeles.

    Devuelve:
        Imagen PIL RGB de tamaño (tamano_px, tamano_px) con origen y arriba.

    Notas no obvias:
        Se invierte el eje vertical (j=n-1 arriba) para que la tapa móvil quede
        en el borde superior y se superponen curvas de nivel sutiles de psi que
        revelan tanto el vórtice primario como los remolinos de esquina.
    """
    rapidez = np.clip(np.hypot(u, v), 0.0, 1.0)
    # Invertir eje j para imagen con y=L arriba
    rap_img = rapidez[::-1, :]
    idx = np.clip(np.round(rap_img * 255.0), 0, 255).astype(np.uint8)
    rgb_small = lut[idx]
    img = Image.fromarray(rgb_small, mode="RGB").resize(
        (tamano_px, tamano_px), Image.Resampling.BICUBIC
    )

    # Extraer contornos de psi sin marco usando matplotlib en buffer RGBA
    psi_max_abs = float(np.max(np.abs(psi)))
    if psi_max_abs > 1e-6:
        fig = plt.figure(figsize=(tamano_px / 100.0, tamano_px / 100.0), dpi=100)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_axis_off()
        ax.patch.set_alpha(0.0)

        n = psi.shape[0]
        x_g = np.linspace(0.0, 1.0, n)
        y_g = np.linspace(0.0, 1.0, n)

        niveles_prim = np.linspace(-0.92 * psi_max_abs, -0.05 * psi_max_abs, 9)
        ax.contour(
            x_g,
            y_g,
            psi,
            levels=niveles_prim,
            colors=[(1.0, 0.95, 0.85, 0.28)],
            linewidths=1.3,
        )

        psi_pos_max = float(np.max(psi))
        if psi_pos_max > 1e-5:
            niveles_sec = np.array([0.12, 0.35, 0.65, 0.88]) * psi_pos_max
            ax.contour(
                x_g,
                y_g,
                psi,
                levels=niveles_sec,
                colors=[(0.85, 0.78, 0.58, 0.45)],
                linewidths=1.4,
                linestyles="dashed",
            )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        plt.close(fig)
        contorno_img = Image.fromarray(buf, mode="RGBA")
        img = Image.alpha_composite(img.convert("RGBA"), contorno_img).convert("RGB")

    return img


def _interpolar_velocidad(
    px: np.ndarray,
    py: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpola bilinealmente (u, v) en coordenadas normalizadas (px, py) in [0, 1]^2.

    Parámetros:
        px: Arreglo 1D de coordenadas x/L.
        py: Arreglo 1D de coordenadas y/L.
        u: Campo horizontal [j, i] (m/s).
        v: Campo vertical [j, i] (m/s).

    Devuelve:
        Tupla (u_p, v_p) con velocidades interpoladas para cada partícula.

    Notas no obvias:
        Mantiene las trazadoras estrictamente acopladas a la solución numérica.
    """
    n = u.shape[0]
    fx = np.clip(px * (n - 1), 0.0, n - 1.000001)
    fy = np.clip(py * (n - 1), 0.0, n - 1.000001)

    i0 = fx.astype(np.int64)
    j0 = fy.astype(np.int64)
    tx = fx - i0
    ty = fy - j0

    w00 = (1.0 - tx) * (1.0 - ty)
    w01 = tx * (1.0 - ty)
    w10 = (1.0 - tx) * ty
    w11 = tx * ty

    u_p = (
        w00 * u[j0, i0]
        + w01 * u[j0, i0 + 1]
        + w10 * u[j0 + 1, i0]
        + w11 * u[j0 + 1, i0 + 1]
    )
    v_p = (
        w00 * v[j0, i0]
        + w01 * v[j0, i0 + 1]
        + w10 * v[j0 + 1, i0]
        + w11 * v[j0 + 1, i0 + 1]
    )
    return u_p, v_p


class SistemaTrazadoras:
    """Gestiona partículas lagrangianas con estelas advectadas por el campo real."""

    def __init__(self, num_particulas: int = 900, long_estela: int = 8, semilla: int = 42) -> None:
        """Inicializa posiciones aleatorias reproducibles y edades escalonadas.

        Parámetros:
            num_particulas: Número de trazadoras simultáneas dentro de la cavidad.
            long_estela: Puntos históricos por partícula para dibujar su estela.
            semilla: Semilla del generador pseudoaleatorio para reproducibilidad.

        Devuelve:
            Nada.

        Notas no obvias:
            La vida finita (3,2 s) evita que las partículas se acumulen en zonas
            estancadas o en paredes después de varias decenas de segundos.
        """
        self.rng = np.random.default_rng(semilla)
        self.n_part = num_particulas
        self.long_estela = long_estela
        self.vida_max = 3.2
        self.px = self.rng.uniform(0.02, 0.98, size=num_particulas)
        self.py = self.rng.uniform(0.02, 0.98, size=num_particulas)
        self.edad = self.rng.uniform(0.0, self.vida_max, size=num_particulas)
        self.hist_x = np.repeat(self.px[:, None], long_estela, axis=1)
        self.hist_y = np.repeat(self.py[:, None], long_estela, axis=1)

    def reiniciar_posiciones(self) -> None:
        """Redistribuye todas las trazadoras uniformemente al cambiar de caso.

        Parámetros:
            Ninguno.

        Devuelve:
            Nada.

        Notas no obvias:
            Evita estelas discontinuas al conmutar entre Re=100 y Re=1000.
        """
        self.px[:] = self.rng.uniform(0.02, 0.98, size=self.n_part)
        self.py[:] = self.rng.uniform(0.02, 0.98, size=self.n_part)
        self.edad[:] = self.rng.uniform(0.0, self.vida_max, size=self.n_part)
        self.hist_x[:] = self.px[:, None]
        self.hist_y[:] = self.py[:, None]

    def avanzar(self, u: np.ndarray, v: np.ndarray, dt_frame: float, subpasos: int = 4) -> None:
        """Advecta las trazadoras un fotograma usando RK2 sobre el campo (u, v).

        Parámetros:
            u: Campo de velocidad horizontal [j, i] (m/s).
            v: Campo de velocidad vertical [j, i] (m/s).
            dt_frame: Duración temporal de un fotograma (s) o escala de advección.
            subpasos: Número de subpasos RK2 por fotograma.

        Devuelve:
            Nada; actualiza posiciones e historial de estela in-place.

        Notas no obvias:
            Las partículas que expiran o salen del interior [0,008; 0,992] se
            reinyectan en posiciones interiores con historial reiniciado.
        """
        h_dt = dt_frame / float(subpasos)
        for _ in range(subpasos):
            u1, v1 = _interpolar_velocidad(self.px, self.py, u, v)
            mx = np.clip(self.px + 0.5 * h_dt * u1, 0.0, 1.0)
            my = np.clip(self.py + 0.5 * h_dt * v1, 0.0, 1.0)
            u2, v2 = _interpolar_velocidad(mx, my, u, v)
            self.px += h_dt * u2
            self.py += h_dt * v2

        self.edad += dt_frame
        reinyectar = (
            (self.edad >= self.vida_max)
            | (self.px <= 0.006)
            | (self.px >= 0.994)
            | (self.py <= 0.006)
            | (self.py >= 0.994)
        )

        # Desplazar historial de estela
        self.hist_x[:, :-1] = self.hist_x[:, 1:]
        self.hist_y[:, :-1] = self.hist_y[:, 1:]
        self.hist_x[:, -1] = self.px
        self.hist_y[:, -1] = self.py

        if np.any(reinyectar):
            k = int(np.sum(reinyectar))
            nx = self.rng.uniform(0.02, 0.98, size=k)
            ny = self.rng.uniform(0.02, 0.98, size=k)
            self.px[reinyectar] = nx
            self.py[reinyectar] = ny
            self.edad[reinyectar] = 0.0
            self.hist_x[reinyectar, :] = nx[:, None]
            self.hist_y[reinyectar, :] = ny[:, None]

    def dibujar(self, lienzo: Image.Image, x0: int, y0: int, tamano: int) -> None:
        """Dibuja las estelas y cabezas brillantes sobre el lienzo RGBA/RGB.

        Parámetros:
            lienzo: Imagen PIL donde se dibuja el cuadro de simulación.
            x0: Coordenada x izquierda de la cavidad (px).
            y0: Coordenada y superior de la cavidad (px).
            tamano: Tamaño cuadrado de la cavidad (px).

        Devuelve:
            Nada; modifica lienzo in-place mediante composición alfa.

        Notas no obvias:
            Atenúa cada trazadora suavemente al nacer y al expirar para evitar
            parpadeos visuales.
        """
        capa = Image.new("RGBA", lienzo.size, (0, 0, 0, 0))
        cdraw = ImageDraw.Draw(capa)

        fase = self.edad / self.vida_max
        fade = np.sin(np.pi * np.clip(fase, 0.0, 1.0)) ** 0.5
        sx = x0 + self.hist_x * tamano
        sy = y0 + (1.0 - self.hist_y) * tamano

        for p in range(self.n_part):
            a_base = int(210 * fade[p])
            if a_base < 20:
                continue
            # Segmento de estela desde cola hasta cabeza
            for s in range(self.long_estela - 1):
                frac = (s + 1) / float(self.long_estela)
                alfa = int(a_base * frac * 0.75)
                cdraw.line(
                    (sx[p, s], sy[p, s], sx[p, s + 1], sy[p, s + 1]),
                    fill=(255, 240, 200, alfa),
                    width=2,
                )
            cx = sx[p, -1]
            cy = sy[p, -1]
            cdraw.ellipse(
                (cx - 2.0, cy - 2.0, cx + 2.0, cy + 2.0),
                fill=(255, 250, 232, min(255, a_base + 30)),
            )

        combinada = Image.alpha_composite(lienzo.convert("RGBA"), capa).convert("RGB")
        lienzo.paste(combinada)


def _dibujar_cabecera_y_escala(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    logo_img: Image.Image,
    fuentes: FuentesReox,
    lut: np.ndarray,
    etiqueta_re: str,
) -> None:
    """Dibuja la cabecera Reox Lab, pastilla de crédito y barra de color común.

    Parámetros:
        img: Lienzo RGB 1080x1920.
        draw: Contexto ImageDraw asociado.
        logo_img: Logo v2 circular RGBA.
        fuentes: Fuentes cargadas.
        lut: Paleta Reox Lab de 256 entradas.
        etiqueta_re: Texto del badge superior derecho (p. ej. 'Re = 1000').

    Devuelve:
        Nada; modifica img/draw in-place.

    Notas no obvias:
        Todo queda estrictamente bajo y = 180 px y la barra de color termina en
        x = 890, y = 1445 para respetar el borde inferior derecho inseguro.
    """
    # Cabecera en y = 184..258 (fuera de los 180 px superiores)
    img_rgba = img.convert("RGBA")
    img_rgba.paste(logo_img, (72, 182), logo_img)
    img.paste(img_rgba.convert("RGB"))

    draw = ImageDraw.Draw(img)
    draw.text((160, 196), "REOX LAB", font=fuentes.header_logo, fill=COLOR_DORADO)

    # Insignia Re en el lado derecho
    bw = draw.textlength(etiqueta_re, font=fuentes.badge)
    bx1 = 1008
    bx0 = int(bx1 - bw - 40)
    draw.rounded_rectangle(
        (bx0, 190, bx1, 248),
        radius=14,
        fill=COLOR_VINO,
        outline=COLOR_DORADO,
        width=2,
    )
    draw.text(
        (bx0 + 20, 198), etiqueta_re, font=fuentes.badge, fill=COLOR_BLANCO
    )

    # Pastilla de crédito bajo cabecera
    texto_cred = "Simulado con Python/Numba"
    cw = draw.textlength(texto_cred, font=fuentes.credito)
    cx0 = 72
    cx1 = int(cx0 + cw + 34)
    draw.rounded_rectangle(
        (cx0, 266, cx1, 318),
        radius=12,
        fill=COLOR_PANEL_OSCURO,
        outline=(95, 78, 44),
        width=2,
    )
    draw.text((cx0 + 17, 271), texto_cred, font=fuentes.credito, fill=COLOR_MARFIL)

    # Barra de color común (m/s), y = 1388..1452, x = 100..880 (fuera de zona inferior derecha)
    cb_x0, cb_x1 = 100, 880
    cb_y0, cb_y1 = 1388, 1416
    grad = np.linspace(0, 255, cb_x1 - cb_x0).astype(np.uint8)
    barra_rgb = np.repeat(lut[grad][None, :, :], cb_y1 - cb_y0, axis=0)
    img.paste(Image.fromarray(barra_rgb, mode="RGB"), (cb_x0, cb_y0))
    draw.rectangle((cb_x0, cb_y0, cb_x1, cb_y1), outline=COLOR_DORADO, width=2)

    marcas = [(0.0, "0,00"), (0.25, "0,25"), (0.50, "0,50"), (0.75, "0,75"), (1.0, "1,00 m/s")]
    for frac, txt in marcas:
        tx = int(cb_x0 + frac * (cb_x1 - cb_x0))
        draw.line((tx, cb_y1, tx, cb_y1 + 6), fill=COLOR_MARFIL, width=2)
        alin = "center" if 0.0 < frac < 1.0 else ("left" if frac == 0.0 else "right")
        if alin == "center":
            tw = draw.textlength(txt, font=fuentes.colorbar_28)
            draw.text((tx - 0.5 * tw, cb_y1 + 10), txt, font=fuentes.colorbar_28, fill=COLOR_MARFIL)
        elif alin == "left":
            draw.text((tx, cb_y1 + 10), txt, font=fuentes.colorbar_28, fill=COLOR_MARFIL)
        else:
            tw = draw.textlength(txt, font=fuentes.colorbar_28)
            draw.text((tx - tw, cb_y1 + 10), txt, font=fuentes.colorbar_28, fill=COLOR_MARFIL)


def _dibujar_marco_cavidad_y_tapa(
    draw: ImageDraw.ImageDraw,
    fuentes: FuentesReox,
    frame_idx: int,
) -> None:
    """Dibuja el borde de la cavidad y las flechas animadas de la tapa móvil.

    Parámetros:
        draw: Contexto ImageDraw.
        fuentes: Fuentes tipográficas.
        frame_idx: Índice de fotograma actual para desplazar las flechas en +x.

    Devuelve:
        Nada.

    Notas no obvias:
        La velocidad de desplazamiento visual de los galones en la tapa es
        constante hacia +x, reflejando U = 1,00 m/s.
    """
    x0, y0, sz = CAV_X0, CAV_Y0, CAV_SIZE
    draw.rectangle((x0 - 2, y0 - 2, x0 + sz + 2, y0 + sz + 2), outline=COLOR_GRIS_SUAVE, width=3)
    # Tapa superior resaltada en dorado
    draw.line((x0 - 2, y0 - 2, x0 + sz + 2, y0 - 2), fill=COLOR_DORADO, width=6)

    # Flechas animadas deslizándose a lo largo de la tapa
    paso_flecha = 110
    despl = (frame_idx * 8) % paso_flecha
    for fx in range(x0 + 30 + despl, x0 + sz - 35, paso_flecha):
        fy = y0 - 18
        draw.line((fx - 20, fy, fx + 12, fy), fill=COLOR_DORADO, width=4)
        draw.polygon([(fx + 18, fy), (fx + 4, fy - 7), (fx + 4, fy + 7)], fill=COLOR_DORADO)


def _dibujar_marcador_vortice(
    draw: ImageDraw.ImageDraw,
    vx: float,
    vy: float,
    etiqueta: str,
    color: tuple[int, int, int],
    fuentes: FuentesReox,
    estilo: str = "solido",
) -> tuple[int, int]:
    """Dibuja el marcador del centro del vórtice sobre la cavidad.

    Parámetros:
        draw: Contexto ImageDraw.
        vx: Coordenada normalizada x/L.
        vy: Coordenada normalizada y/L.
        etiqueta: Texto descriptivo en español.
        color: Color RGB del marcador.
        fuentes: Fuentes cargadas.
        estilo: 'solido' o 'fantasma' (referencia comparativa).

    Devuelve:
        Coordenadas en píxeles (px, py) del centro dibujado.

    Notas no obvias:
        Coloca la etiqueta evitando salirse de los bordes de la cavidad.
    """
    px = int(round(CAV_X0 + vx * CAV_SIZE))
    py = int(round(CAV_Y0 + (1.0 - vy) * CAV_SIZE))

    if estilo == "solido":
        r = 16
        draw.ellipse((px - r, py - r, px + r, py + r), outline=color, width=4)
        draw.line((px - 24, py, px - 8, py), fill=color, width=3)
        draw.line((px + 8, py, px + 24, py), fill=color, width=3)
        draw.line((px, py - 24, px, py - 8), fill=color, width=3)
        draw.line((px, py + 8, px, py + 24), fill=color, width=3)
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=COLOR_BLANCO)
    else:
        r = 14
        draw.ellipse((px - r, py - r, px + r, py + r), outline=color, width=3)
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)

    if etiqueta:
        tw = draw.textlength(etiqueta, font=fuentes.etiqueta_30)
        tx = int(np.clip(px + 24, CAV_X0 + 16, CAV_X0 + CAV_SIZE - tw - 24))
        ty = int(np.clip(py - 46, CAV_Y0 + 16, CAV_Y0 + CAV_SIZE - 50))
        draw.rounded_rectangle(
            (tx - 10, ty - 6, tx + tw + 10, ty + 38),
            radius=8,
            fill=(19, 19, 21),
            outline=color,
            width=2,
        )
        draw.text((tx, ty), etiqueta, font=fuentes.etiqueta_30, fill=color)

    return px, py


def _dibujar_tarjeta_final(
    logo_grande: Image.Image,
    fuentes: FuentesReox,
) -> Image.Image:
    """Construye la tarjeta final Reox Lab (42-45 s) sobre fondo vino #80001E.

    Parámetros:
        logo_grande: Logo v2 circular grande RGBA.
        fuentes: Fuentes cargadas.

    Devuelve:
        Imagen PIL RGB 1080x1920 lista para copiar en los últimos 90 fotogramas.

    Notas no obvias:
        Ubica todos los elementos dentro de y in [340, 1380] para respetar las
        zonas seguras superior (180 px), inferior (320 px) y derecha inferior.
    """
    img = Image.new("RGB", (ANCHO, ALTO), COLOR_VINO)
    draw = ImageDraw.Draw(img)

    # Aro decorativo sutil dorado
    draw.rounded_rectangle(
        (54, 210, ANCHO - 54, 1540),
        radius=36,
        outline=(168, 128, 62),
        width=3,
    )

    lx = (ANCHO - logo_grande.width) // 2
    ly = 370
    rgba = img.convert("RGBA")
    rgba.paste(logo_grande, (lx, ly), logo_grande)
    img = rgba.convert("RGB")
    draw = ImageDraw.Draw(img)

    dibujar_texto_mixto(
        draw,
        (ANCHO // 2, 700),
        "¡Suscríbete!",
        fuentes.tarjeta_titulo_72,
        fuentes.fallback_58,
        COLOR_DORADO,
        alinear="center",
    )
    dibujar_texto_mixto(
        draw,
        (ANCHO // 2, 835),
        "Ciencia y tecnología sin humo",
        fuentes.tarjeta_sub_46,
        fuentes.fallback_50,
        COLOR_BLANCO,
        alinear="center",
    )
    draw.line((320, 945, ANCHO - 320, 945), fill=COLOR_DORADO, width=3)
    dibujar_texto_mixto(
        draw,
        (ANCHO // 2, 995),
        "@reoxlab",
        fuentes.tarjeta_handle_52,
        fuentes.fallback_50,
        COLOR_DORADO,
        alinear="center",
    )
    return img


def _indice_snapshot_para_tiempo(snap_t: np.ndarray, t_objetivo: float) -> int:
    """Encuentra el índice de instantánea más cercano al tiempo físico objetivo.

    Parámetros:
        snap_t: Arreglo 1D de tiempos físicos guardados (s).
        t_objetivo: Tiempo físico deseado (s).

    Devuelve:
        Índice entero válido dentro de snap_t.

    Notas no obvias:
        Se usa para animar el arranque transitorio real durante 3-10 s y 10-20 s.
    """
    idx = int(np.searchsorted(snap_t, t_objetivo, side="left"))
    return int(np.clip(idx, 0, len(snap_t) - 1))


def renderizar_todo(
    ruta_datos: str | Path = "data/simulaciones_129.npz",
    ruta_metricas: str | Path = "data/metricas.json",
    ruta_video: str | Path = "video/navier-stokes-9x16-v100.mp4",
    ruta_portada: str | Path = "video/navier-stokes-portada.png",
    dir_frames: str | Path = "video/frames",
) -> Path:
    """Renderiza el vídeo completo de 45,0 s, la portada y los fotogramas clave.

    Parámetros:
        ruta_datos: Archivo .npz con campos finales e instantáneas temporales.
        ruta_metricas: Archivo JSON con métricas medidas de Re=100 y Re=1000.
        ruta_video: Ruta destino del MP4 maestro.
        ruta_portada: Ruta destino de la portada 1080x1920 PNG.
        dir_frames: Carpeta donde guardar los 5 fotogramas clave para inspección.

    Devuelve:
        Path del vídeo MP4 generado.

    Notas no obvias:
        Si los archivos de simulación aún no existen, los ejecuta primero.
        Tubería directa a ffmpeg sin generar 1350 PNG temporales en disco.
    """
    p_datos = Path(ruta_datos)
    p_met = Path(ruta_metricas)
    if not p_datos.exists() or not p_met.exists():
        ejecutar_simulaciones_y_guardar(p_datos.parent)

    datos = np.load(p_datos)
    with p_met.open("r", encoding="utf-8") as fh:
        metricas = json.load(fh)

    m100 = metricas["Re100"]
    m1000 = metricas["Re1000"]

    u_100 = datos["u_100"]
    v_100 = datos["v_100"]
    psi_100 = datos["psi_100"]
    snap_t_100 = datos["snap_t_100"]
    snap_u_100 = datos["snap_u_100"]
    snap_v_100 = datos["snap_v_100"]
    snap_psi_100 = datos["snap_psi_100"]

    u_1000 = datos["u_1000"]
    v_1000 = datos["v_1000"]
    psi_1000 = datos["psi_1000"]
    snap_t_1000 = datos["snap_t_1000"]
    snap_u_1000 = datos["snap_u_1000"]
    snap_v_1000 = datos["snap_v_1000"]
    snap_psi_1000 = datos["snap_psi_1000"]

    fuentes = cargar_fuentes()
    lut = construir_paleta_reox_lut()
    logo_cabecera = cargar_logo_circular(Path("assets/logo-v2.png"), 74)
    logo_tarjeta = cargar_logo_circular(Path("assets/logo-v2.png"), 270)

    # Pre-renderizar fondos estacionarios y caché para instantáneas transitorias
    fondo_100_final = renderizar_fondo_cavidad(u_100, v_100, psi_100, lut)
    fondo_1000_final = renderizar_fondo_cavidad(u_1000, v_1000, psi_1000, lut)
    cache_fondos: dict[tuple[int, int], Image.Image] = {}

    tarjeta_final = _dibujar_tarjeta_final(logo_tarjeta, fuentes)

    trazadoras = SistemaTrazadoras(num_particulas=850, long_estela=8, semilla=2027)

    p_video = Path(ruta_video)
    p_video.parent.mkdir(parents=True, exist_ok=True)
    p_portada = Path(ruta_portada)
    p_portada.parent.mkdir(parents=True, exist_ok=True)
    p_frames = Path(dir_frames)
    p_frames.mkdir(parents=True, exist_ok=True)

    # Precalentar trazadoras sobre Re=1000 para abrir en movimiento desde frame 0
    for _ in range(36):
        trazadoras.avanzar(u_1000, v_1000, 1.0 / FPS, subpasos=3)

    fotogramas_control = {
        30: p_frames / "frame_t01s_gancho.png",
        450: p_frames / "frame_t15s_cambio.png",
        660: p_frames / "frame_t22s_codigo.png",
        1170: p_frames / "frame_t39s_veredicto.png",
        1305: p_frames / "frame_t43_5s_tarjeta.png",
    }

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{ANCHO}x{ALTO}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(RUTA_AUDIO_AMBIENTE),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-t",
        f"{DURACION_S:.3f}",
        "-movflags",
        "+faststart",
        str(p_video),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    vx100, vy100 = float(m100["vortice_x_L"]), float(m100["vortice_y_L"])
    vx1000, vy1000 = float(m1000["vortice_x_L"]), float(m1000["vortice_y_L"])
    dist100 = float(m100["distancia_al_centro_L"])
    dist1000 = float(m1000["distancia_al_centro_L"])
    psi_max_1000 = float(m1000["psi_max_abs_m2_s"])

    prev_caso = "1000"

    for f_idx in range(TOTAL_FRAMES):
        t_vid = f_idx / float(FPS)

        if t_vid >= 42.0:
            frame = tarjeta_final.copy()
        else:
            frame = Image.new("RGB", (ANCHO, ALTO), COLOR_CARBON)
            draw = ImageDraw.Draw(frame)

            # Selección de campo físico y fase del relato
            if t_vid < 3.0:
                # 0-3 s: Gancho (Re = 1000 en movimiento desde el fotograma 0)
                caso_badge = "Re = 1000"
                u_cur, v_cur = u_1000, v_1000
                fondo_cav = fondo_1000_final
                caso_activo = "1000"
                titulo = "¿Por qué una tapa arrastra todo el fluido?"
                subtitulo = "Cavidad cuadrada 1,00 m · tapa a 1,00 m/s"
                dato_texto = "Malla 129×129  ·  flujo laminar 2D"
                usar_gancho_font = True
            elif t_vid < 10.0:
                # 3-10 s: Referencia Re = 100 (evolución real 0,5 s -> estacionario)
                caso_badge = "Re = 100"
                caso_activo = "100"
                if prev_caso != caso_activo:
                    trazadoras.reiniciar_posiciones()
                frac_t = min(1.0, (t_vid - 3.0) / 4.0)
                t_sim = 0.5 + frac_t * (float(snap_t_100[-1]) - 0.5)
                s_idx = _indice_snapshot_para_tiempo(snap_t_100, t_sim)
                u_cur = snap_u_100[s_idx]
                v_cur = snap_v_100[s_idx]
                clave = (100, s_idx)
                if clave not in cache_fondos:
                    cache_fondos[clave] = renderizar_fondo_cavidad(
                        u_cur, v_cur, snap_psi_100[s_idx], lut
                    )
                fondo_cav = cache_fondos[clave]
                titulo = "Referencia: Re = 100"
                subtitulo = "Viscosidad ν = 0,0100 m²/s"
                dato_texto = f"Centro: ({vx100:.3f}; {vy100:.3f}) m".replace(".", ",")
                usar_gancho_font = False
            elif t_vid < 20.0:
                # 10-20 s: Cambio Re = 1000 (evolución real 1,0 s -> estacionario)
                caso_badge = "Re = 1000"
                caso_activo = "1000"
                if prev_caso != caso_activo:
                    trazadoras.reiniciar_posiciones()
                frac_t = min(1.0, (t_vid - 10.0) / 6.0)
                t_sim = 1.0 + frac_t * (float(snap_t_1000[-1]) - 1.0)
                s_idx = _indice_snapshot_para_tiempo(snap_t_1000, t_sim)
                u_cur = snap_u_1000[s_idx]
                v_cur = snap_v_1000[s_idx]
                clave = (1000, s_idx)
                if clave not in cache_fondos:
                    cache_fondos[clave] = renderizar_fondo_cavidad(
                        u_cur, v_cur, snap_psi_1000[s_idx], lut
                    )
                fondo_cav = cache_fondos[clave]
                titulo = "Cambio: Re = 1000"
                subtitulo = "Viscosidad ν = 0,00100 m²/s (10× menor)"
                dato_texto = f"Centro: ({vx1000:.3f}; {vy1000:.3f}) m".replace(".", ",")
                usar_gancho_font = False
            elif t_vid < 24.0:
                # 20-24 s: Núcleo técnico
                caso_badge = "Re = 1000"
                caso_activo = "1000"
                u_cur, v_cur = u_1000, v_1000
                fondo_cav = fondo_1000_final
                titulo = "Núcleo del solver"
                subtitulo = "Vorticidad ω y función de corriente ψ"
                dato_texto = "Divergencia máx < 10⁻¹⁴ s⁻¹"
                usar_gancho_font = False
            elif t_vid < 36.0:
                # 24-36 s: Contraste alternado Re=100 / Re=1000 cada 3 s
                bloque = int((t_vid - 24.0) // 3.0)
                es_100 = (bloque % 2) == 0
                if es_100:
                    caso_badge = "Re = 100"
                    caso_activo = "100"
                    u_cur, v_cur = u_100, v_100
                    fondo_cav = fondo_100_final
                    dato_texto = f"Dist. al centro: {dist100:.3f} m".replace(".", ",")
                else:
                    caso_badge = "Re = 1000"
                    caso_activo = "1000"
                    u_cur, v_cur = u_1000, v_1000
                    fondo_cav = fondo_1000_final
                    dato_texto = f"Dist. al centro: {dist1000:.3f} m".replace(".", ",")
                if prev_caso != caso_activo:
                    trazadoras.reiniciar_posiciones()
                titulo = "Contraste: misma escala"
                subtitulo = "El remolino se centra al subir Re"
                usar_gancho_font = False
            else:
                # 36-42 s: Veredicto
                caso_badge = "Re = 1000"
                caso_activo = "1000"
                if prev_caso != caso_activo:
                    trazadoras.reiniciar_posiciones()
                u_cur, v_cur = u_1000, v_1000
                fondo_cav = fondo_1000_final
                titulo = "La viscosidad arrastra el fluido"
                subtitulo = "La inercia centra el remolino principal"
                dato_texto = f"|ψ| máx = {psi_max_1000:.3f} m²/s (estacionario)".replace(
                    ".", ","
                )
                usar_gancho_font = False

            prev_caso = caso_activo

            # Advectar trazadoras reales con dt visual suave ligado al campo (u, v)
            trazadoras.avanzar(u_cur, v_cur, 1.0 / FPS, subpasos=3)

            # Pegar fondo de simulación y dibujar trazadoras reales
            frame.paste(fondo_cav, (CAV_X0, CAV_Y0))
            trazadoras.dibujar(frame, CAV_X0, CAV_Y0, CAV_SIZE)
            draw = ImageDraw.Draw(frame)

            _dibujar_cabecera_y_escala(frame, draw, logo_cabecera, fuentes, lut, caso_badge)
            draw = ImageDraw.Draw(frame)
            _dibujar_marco_cavidad_y_tapa(draw, fuentes, f_idx)

            # Título y subtítulo (y = 335..432)
            if usar_gancho_font:
                dibujar_texto_mixto(
                    draw,
                    (ANCHO // 2, 336),
                    titulo,
                    fuentes.gancho_44,
                    fuentes.fallback_50,
                    COLOR_BLANCO,
                    alinear="center",
                )
            else:
                dibujar_texto_mixto(
                    draw,
                    (ANCHO // 2, 326),
                    titulo,
                    fuentes.titulo_58,
                    fuentes.fallback_58,
                    COLOR_BLANCO,
                    alinear="center",
                )
            dibujar_texto_mixto(
                draw,
                (ANCHO // 2, 396),
                subtitulo,
                fuentes.subtitulo_36,
                fuentes.fallback_36,
                COLOR_DORADO,
                alinear="center",
            )

            # Anotaciones específicas por segmento sobre la simulación
            if 3.0 <= t_vid < 10.0:
                # Señalar tapa a 1,00 m/s y vórtice primario Re=100
                draw.rounded_rectangle(
                    (CAV_X0 + 24, CAV_Y0 + 22, CAV_X0 + 340, CAV_Y0 + 68),
                    radius=10,
                    fill=(19, 19, 21),
                    outline=COLOR_DORADO,
                    width=2,
                )
                draw.text(
                    (CAV_X0 + 38, CAV_Y0 + 27),
                    "Tapa: 1,00 m/s →",
                    font=fuentes.etiqueta_30,
                    fill=COLOR_DORADO,
                )
                _dibujar_marcador_vortice(
                    draw, vx100, vy100, "Remolino primario", COLOR_DORADO, fuentes
                )
            elif 10.0 <= t_vid < 20.0:
                _dibujar_marcador_vortice(
                    draw, vx1000, vy1000, "Remolino primario", COLOR_DORADO, fuentes
                )
                if t_vid >= 14.0:
                    # Señalar remolino secundario inferior derecho
                    cx_esq = CAV_X0 + int(0.84 * CAV_SIZE)
                    cy_esq = CAV_Y0 + int(0.89 * CAV_SIZE)
                    draw.ellipse(
                        (cx_esq - 14, cy_esq - 14, cx_esq + 14, cy_esq + 14),
                        outline=COLOR_MARFIL,
                        width=3,
                    )
                    lbl_esq = "Remolino de esquina"
                    lw = draw.textlength(lbl_esq, font=fuentes.etiqueta_30)
                    lx0 = cx_esq - lw - 24
                    ly0 = cy_esq - 66
                    draw.rounded_rectangle(
                        (lx0 - 12, ly0 - 6, lx0 + lw + 12, ly0 + 38),
                        radius=8,
                        fill=(19, 19, 21),
                        outline=COLOR_MARFIL,
                        width=2,
                    )
                    draw.text((lx0, ly0), lbl_esq, font=fuentes.etiqueta_30, fill=COLOR_MARFIL)
                    draw.line((lx0 + lw * 0.7, ly0 + 38, cx_esq - 8, cy_esq - 10), fill=COLOR_MARFIL, width=3)
            elif 20.0 <= t_vid < 24.0:
                # Tarjeta fija de 5 líneas clave del solver (<= 40 caracteres por línea)
                lineas_codigo = [
                    "# Transporte de vorticidad y Poisson",
                    "dw = -(u_ij * dwdx + v_ij * dwdy)",
                    "dw += nu * lap_w",
                    "omega_next[j, i] = omega[j, i] + dt * dw",
                    "res = _resolver_poisson_multigrid(...)",
                ]
                panel_x0, panel_y0 = CAV_X0 + 30, CAV_Y0 + 70
                panel_x1, panel_y1 = CAV_X0 + CAV_SIZE - 30, CAV_Y0 + 335
                capa_cod = Image.new("RGBA", frame.size, (0, 0, 0, 0))
                cdraw = ImageDraw.Draw(capa_cod)
                cdraw.rounded_rectangle(
                    (panel_x0, panel_y0, panel_x1, panel_y1),
                    radius=18,
                    fill=(19, 19, 21, 228),
                    outline=COLOR_DORADO + (255,),
                    width=3,
                )
                frame = Image.alpha_composite(frame.convert("RGBA"), capa_cod).convert("RGB")
                draw = ImageDraw.Draw(frame)
                for idx_l, lin in enumerate(lineas_codigo):
                    col_l = COLOR_GRIS_SUAVE if lin.startswith("#") else COLOR_MARFIL
                    if "dw" in lin or "omega_next" in lin:
                        col_l = COLOR_DORADO if idx_l == 3 else COLOR_MARFIL
                    draw.text(
                        (panel_x0 + 28, panel_y0 + 26 + idx_l * 44),
                        lin,
                        font=fuentes.codigo_30,
                        fill=col_l,
                    )
            elif 24.0 <= t_vid < 36.0:
                # Marcar ambos centros y línea de desplazamiento entre Re=100 y Re=1000
                p100 = (
                    int(round(CAV_X0 + vx100 * CAV_SIZE)),
                    int(round(CAV_Y0 + (1.0 - vy100) * CAV_SIZE)),
                )
                p1000 = (
                    int(round(CAV_X0 + vx1000 * CAV_SIZE)),
                    int(round(CAV_Y0 + (1.0 - vy1000) * CAV_SIZE)),
                )
                draw.line((p100[0], p100[1], p1000[0], p1000[1]), fill=COLOR_BLANCO, width=3)
                if caso_activo == "100":
                    _dibujar_marcador_vortice(
                        draw, vx1000, vy1000, "", COLOR_GRIS_SUAVE, fuentes, estilo="fantasma"
                    )
                    _dibujar_marcador_vortice(
                        draw, vx100, vy100, "Centro Re = 100", COLOR_DORADO, fuentes
                    )
                else:
                    _dibujar_marcador_vortice(
                        draw, vx100, vy100, "", COLOR_GRIS_SUAVE, fuentes, estilo="fantasma"
                    )
                    _dibujar_marcador_vortice(
                        draw, vx1000, vy1000, "Centro Re = 1000", COLOR_DORADO, fuentes
                    )
            elif 36.0 <= t_vid < 42.0:
                # Ecuación de Navier-Stokes breve y legible sobre fondo semitransparente
                eq_txt = "∂u/∂t + (u·∇)u = −∇p/ρ + ν∇²u"
                eq_w = draw.textlength(eq_txt, font=fuentes.ecuacion_38)
                ex0 = int((ANCHO - eq_w) * 0.5 - 32)
                ex1 = int((ANCHO + eq_w) * 0.5 + 32)
                ey0, ey1 = CAV_Y0 + 36, CAV_Y0 + 114
                capa_eq = Image.new("RGBA", frame.size, (0, 0, 0, 0))
                edraw = ImageDraw.Draw(capa_eq)
                edraw.rounded_rectangle(
                    (ex0, ey0, ex1, ey1),
                    radius=16,
                    fill=(19, 19, 21, 224),
                    outline=COLOR_DORADO + (255,),
                    width=3,
                )
                frame = Image.alpha_composite(frame.convert("RGBA"), capa_eq).convert("RGB")
                draw = ImageDraw.Draw(frame)
                draw.text(
                    ((ANCHO - eq_w) * 0.5, ey0 + 16),
                    eq_txt,
                    font=fuentes.ecuacion_38,
                    fill=COLOR_BLANCO,
                )

            # Pastilla de dato principal (y = 1474..1568, x = 72..928 -> fuera de 320 px inf y 130 px der-inf)
            pill_x0, pill_x1 = 72, 928
            pill_cx = (pill_x0 + pill_x1) // 2
            draw.rounded_rectangle(
                (pill_x0, 1472, pill_x1, 1564),
                radius=18,
                fill=COLOR_PANEL_OSCURO,
                outline=COLOR_DORADO,
                width=2,
            )
            f_dato_main = fuentes.dato_50
            f_dato_fb = fuentes.fallback_50
            tw_dato, _ = _medir_texto_con_respaldo(draw, dato_texto, f_dato_main, f_dato_fb)
            if tw_dato > (pill_x1 - pill_x0 - 44):
                sz_fit = max(38, int(50 * (pill_x1 - pill_x0 - 44) / tw_dato))
                f_dato_main = _cargar_montserrat(sz_fit, 700)
                f_dato_fb = ImageFont.truetype(str(RUTA_DEJAVU_SANS), sz_fit)
                dy_fit = 1488 + (50 - sz_fit) // 2
            else:
                dy_fit = 1488
            dibujar_texto_mixto(
                draw,
                (pill_cx, dy_fit),
                dato_texto,
                f_dato_main,
                f_dato_fb,
                COLOR_DORADO,
                alinear="center",
            )

        if f_idx in fotogramas_control:
            frame.save(fotogramas_control[f_idx])
        if f_idx == 30:
            # Portada representativa 1080x1920 con título legible y logo
            portada = frame.copy()
            pdraw = ImageDraw.Draw(portada)
            pdraw.rounded_rectangle(
                (72, 1472, 928, 1564),
                radius=18,
                fill=COLOR_VINO,
                outline=COLOR_DORADO,
                width=3,
            )
            dibujar_texto_mixto(
                pdraw,
                (500, 1488),
                "NAVIER–STOKES  ·  Re = 1000",
                fuentes.dato_50,
                fuentes.fallback_50,
                COLOR_DORADO,
                alinear="center",
            )
            portada.save(p_portada)

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg falló con código {ret}:\n{stderr_out}")

    return p_video


def main() -> None:
    """Punto de entrada CLI para renderizar el vídeo completo y fotogramas clave.

    Parámetros:
        Ninguno.

    Devuelve:
        Nada; imprime la ruta final del MP4 generado.

    Notas no obvias:
        Invocar como `python3 -m src.render` desde la raíz del proyecto.
    """
    ruta = renderizar_todo()
    print(f"Vídeo renderizado en: {ruta}")


if __name__ == "__main__":
    main()
