"""
Colour palettes for Enlighten UI.

Applications should use semantic colour roles rather than hard-coded values.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Palette:
    name: str

    background: str
    surface: str
    surface_alt: str
    border: str

    text: str
    text_muted: str
    text_inverse: str

    primary: str
    primary_hover: str
    primary_pressed: str

    accent: str
    accent_hover: str

    success: str
    warning: str
    danger: str

    disabled_bg: str
    disabled_fg: str

    focus: str


LIGHT_PALETTE = Palette(
    name="light",

    background="#F4F6F8",
    surface="#FFFFFF",
    surface_alt="#E9EEF2",
    border="#C8D0D6",

    text="#252A2E",
    text_muted="#66717A",
    text_inverse="#FFFFFF",

    primary="#0D6670",
    primary_hover="#0A5660",
    primary_pressed="#08464E",

    accent="#B86F3D",
    accent_hover="#9F5E33",

    success="#2F7D5B",
    warning="#A66B16",
    danger="#B54444",

    disabled_bg="#DDE2E6",
    disabled_fg="#8A949C",

    focus="#B86F3D",
)


DARK_PALETTE = Palette(
    name="dark",

    background="#151A1E",
    surface="#1D2429",
    surface_alt="#263037",
    border="#3A464E",

    text="#F2F4F5",
    text_muted="#A7B0B6",
    text_inverse="#121619",

    primary="#2B9BA5",
    primary_hover="#36ABB5",
    primary_pressed="#238891",

    accent="#D08A58",
    accent_hover="#DF9866",

    success="#5EB487",
    warning="#D39A42",
    danger="#D76A6A",

    disabled_bg="#303940",
    disabled_fg="#727D85",

    focus="#D08A58",
)


PALETTES = {
    "light": LIGHT_PALETTE,
    "dark": DARK_PALETTE,
}


def get_palette(name: str) -> Palette:
    """
    Return a palette by name.

    Falls back safely to the light palette when an unknown name is supplied.
    """
    return PALETTES.get(name.lower(), LIGHT_PALETTE)
