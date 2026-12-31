"""Lo que comparten los tres idiomas: normalización de texto, datos de las motos y cálculo de la garantía."""
import re
import unicodedata


def normalizar(texto):
    """Minúsculas, sin tildes ni diéresis y sin espacios repetidos."""
    texto = str(texto).replace("ß", "ss")
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", texto).strip()


def solo_alfanumerico(texto):
    return re.sub(r"[^0-9a-z]", "", normalizar(texto))


MOTOS = {  # historial de motos por placa (simulado). Sin nombre ni contacto de la persona propietaria: mínimo privilegio.
    "KTR45F": {"modelo": "Pulsar NS 200", "meses_desde_compra": 14, "km": 9500, "mantenimientos_al_dia": True},
    "BCD34E": {"modelo": "NKD 125", "meses_desde_compra": 20, "km": 23500, "mantenimientos_al_dia": True},
}
LIMITES = {"motor": ("P01", 24, 20000), "caja": ("P01", 24, 20000), "arranque": ("P02", 12, None),
           "traccion": ("P10", 36, 30000)}   # (cláusula, meses, km) tomados de la política


def evaluar_garantia(clave, meses, km, mantenimientos_al_dia):
    """Reglas de la garantía, iguales en todos los idiomas. Devuelve la cláusula, sus límites, los motivos por los que no
    aplica (vacío si aplica) y si depende de que los mantenimientos se hayan hecho en talleres autorizados."""
    clausula, lim_meses, lim_km = LIMITES[clave]
    motivos = []
    if meses > lim_meses:
        motivos.append("meses")
    if lim_km and km is not None and km > lim_km:
        motivos.append("km")
    if clausula == "P01" and mantenimientos_al_dia is False:
        motivos.append("mantenimientos")
    return clausula, lim_meses, lim_km, motivos, clausula == "P01" and mantenimientos_al_dia is None
