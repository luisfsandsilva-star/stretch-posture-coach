"""English / Spanish user-facing text. The user picks the language (``ui.language``, ``--lang``, or the web/VR
selector); everything shown or spoken by the program goes through ``t()``.

Keys are stable identifiers; CSV columns and JSON keys stay in English so data from sessions in either language
can be pooled."""

from __future__ import annotations

LANGS = ("en", "es")

_T: dict[str, dict[str, str]] = {
    # ---- postural positions and views (cerebral palsy observation, PPAS)
    "pos.supine": {"en": "Supine", "es": "Supino"},
    "pos.prone": {"en": "Prone", "es": "Prono"},
    "pos.sitting": {"en": "Sitting", "es": "Sedestación"},
    "pos.standing": {"en": "Standing", "es": "Bipedestación"},
    "view.frontal": {"en": "FRONTAL", "es": "FRONTAL"},
    "view.sagittal": {"en": "SAGITTAL / PROFILE", "es": "SAGITAL / PERFIL"},
    # ---- indicators (degrees)
    "m.elbow_l": {"en": "Left elbow", "es": "Codo izq"},
    "m.elbow_r": {"en": "Right elbow", "es": "Codo der"},
    "m.shoulder_l": {"en": "Left shoulder", "es": "Hombro izq"},
    "m.shoulder_r": {"en": "Right shoulder", "es": "Hombro der"},
    "m.hip_l": {"en": "Left hip", "es": "Cadera izq"},
    "m.hip_r": {"en": "Right hip", "es": "Cadera der"},
    "m.knee_l": {"en": "Left knee", "es": "Rodilla izq"},
    "m.knee_r": {"en": "Right knee", "es": "Rodilla der"},
    "m.trunk_tilt": {"en": "Trunk tilt", "es": "Inclinación tronco"},
    "m.shoulder_level": {"en": "Shoulder level", "es": "Desnivel hombros"},
    "m.pelvis_level": {"en": "Pelvis level", "es": "Desnivel pelvis"},
    "m.head_tilt": {"en": "Head tilt", "es": "Inclinación cabeza"},
    "m.asym_elbows": {"en": "Elbow asym.", "es": "Dif. codos"},
    "m.asym_shoulders": {"en": "Shoulder asym.", "es": "Dif. hombros"},
    "m.asym_hips": {"en": "Hip asym.", "es": "Dif. caderas"},
    "m.asym_knees": {"en": "Knee asym.", "es": "Dif. rodillas"},
    "m.symmetry_index": {"en": "Symmetry index", "es": "Índice de simetría"},
    # ---- panel
    "panel.title": {"en": "POSTURAL OBSERVATION ASSISTANT", "es": "ASISTENTE DE OBSERVACIÓN POSTURAL"},
    "panel.position": {"en": "Position: {x}", "es": "Posición: {x}"},
    "panel.view": {"en": "VIEW: {x}", "es": "VISTA: {x}"},
    "panel.view_hint": {
        "en": "E/R does not move the camera: place it physically.",
        "es": "E/R no mueve la cámara: colócala físicamente.",
    },
    "panel.time": {"en": "Session time: {x:5.1f} s", "es": "Tiempo de sesión: {x:5.1f} s"},
    "panel.detected": {"en": "PERSON DETECTED", "es": "PERSONA DETECTADA"},
    "panel.not_detected": {"en": "NOT ENOUGH KEYPOINTS", "es": "SIN DETECCIÓN SUFICIENTE"},
    "panel.points": {"en": "Keypoints: {n}/17", "es": "Puntos detectados: {n}/17"},
    "panel.conf": {"en": "Mean confidence: {x:.2f}", "es": "Confianza promedio: {x:.2f}"},
    "panel.indicators": {"en": "GEOMETRIC INDICATORS (degrees)", "es": "INDICADORES GEOMÉTRICOS (grados)"},
    "panel.bar_note": {
        "en": "Bar/colour: relative size, not a clinical criterion",
        "es": "Barra/color: magnitud relativa, no criterio clínico",
    },
    "panel.symmetry": {"en": "SYMMETRY", "es": "SIMETRÍA"},
    "panel.most_asym": {
        "en": "Largest asymmetry: {x} ({v:.0f} deg)",
        "es": "Mayor asimetría: {x} ({v:.0f} grados)",
    },
    "panel.risk": {"en": "RULA {rula}  REBA {reba}", "es": "RULA {rula}  REBA {reba}"},
    "panel.keys": {
        "en": "Keys: 1-4 position | E frontal | R sagittal | G record PPAS | L language | Q quit",
        "es": "Teclas: 1-4 posición | E frontal | R sagital | G registrar PPAS | L idioma | Q salir",
    },
    "panel.disclaimer": {
        "en": "Observation support only; not a diagnosis",
        "es": "Apoyo observacional; no es diagnóstico",
    },
    # ---- PPAS manual entry (the professional types every score)
    "ppas.title": {"en": "PPAS ENTRY", "es": "REGISTRO PPAS"},
    "ppas.ability": {"en": "Postural ability: press 1 to 7", "es": "Habilidad postural: pulsa 1 a 7"},
    "ppas.frontal": {
        "en": "Frontal postural quality: press 0 to 6",
        "es": "Calidad postural frontal: pulsa 0 a 6",
    },
    "ppas.sagittal": {
        "en": "Sagittal postural quality: press 0 to 6",
        "es": "Calidad postural sagital: pulsa 0 a 6",
    },
    "ppas.support": {
        "en": "Support: 0 none | 1 manual | 2 cushions | 3 other",
        "es": "Soporte: 0 ninguno | 1 manual | 2 cojines | 3 otro",
    },
    "ppas.cancel": {"en": "Backspace/X cancels the entry", "es": "Retroceso/X cancela el registro"},
    "ppas.saved": {"en": "PPAS entry saved", "es": "Registro PPAS guardado"},
    "ppas.cancelled": {"en": "PPAS entry cancelled", "es": "Registro PPAS cancelado"},
    "support.none": {"en": "none", "es": "ninguno"},
    "support.manual": {"en": "manual", "es": "manual"},
    "support.cushions": {"en": "cushions", "es": "cojines"},
    "support.other": {"en": "other", "es": "otro"},
    # ---- robot start / end of session
    "robot.homing": {
        "en": "Homing the arm. Keep the area around the robot clear.",
        "es": "Calibrando el brazo. Mantén libre el área alrededor del robot.",
    },
    "robot.home_blocked": {
        "en": "Not homing the arm: something is within reach of it ({x}).",
        "es": "No calibro el brazo: hay algo a su alcance ({x}).",
    },
    "robot.ready": {"en": "Arm in its ready position.", "es": "Brazo en posición de inicio."},
    "robot.stowing": {
        "en": "Session finished. Returning the arm to its resting position.",
        "es": "Sesión terminada. Regresando el brazo a su posición de reposo.",
    },
    "robot.stow_blocked": {
        "en": "Stopped lowering the arm: obstacle below it ({x}).",
        "es": "Dejé de bajar el brazo: hay un obstáculo debajo ({x}).",
    },
    "robot.stowed": {"en": "Robot at rest.", "es": "Robot en reposo."},
    "robot.no_obstacle_data": {
        "en": "Not moving the arm: the lidar is not sending data, so I can't check that the way is clear.",
        "es": "No muevo el brazo: el lidar no está enviando datos y no puedo revisar que el paso esté libre.",
    },
    "robot.arm_not_now": {
        "en": "The arm can't move right now ({mode}).",
        "es": "El brazo no se puede mover ahora ({mode}).",
    },
    # ---- language
    "lang.name": {"en": "English", "es": "Español"},
    "lang.switched": {"en": "Language: English", "es": "Idioma: español"},
}


def norm_lang(lang: str | None) -> str:
    """'es', 'Spanish', 'español', 'es-MX' -> 'es'; anything else -> 'en'."""
    s = str(lang or "en").strip().lower()
    return "es" if s.startswith(("es", "span", "espa")) else "en"


def t(key: str, lang: str | None = "en", **kw) -> str:
    entry = _T.get(key)
    if entry is None:
        return key
    text = entry.get(norm_lang(lang)) or entry["en"]
    return text.format(**kw) if kw else text


def table(lang: str | None) -> dict[str, str]:
    """Every string in one language (served to the web and VR pages)."""
    lg = norm_lang(lang)
    return {k: v.get(lg, v["en"]) for k, v in _T.items()}


def coach_language(lang: str | None) -> str:
    """The coach's ``language`` setting for a UI language."""
    return "Spanish" if norm_lang(lang) == "es" else "English"
