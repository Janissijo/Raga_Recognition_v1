"""Musicological reference metadata for the 14 supported Hindustani ragas."""

from __future__ import annotations

RAGA_METADATA: dict[str, dict[str, str]] = {
    "ASAVARI": {
        "name": "Asavari",
        "thaat": "Asavari",
        "time": "Late morning (9 AM – 12 PM)",
        "vadi_samvadi": "Dha (komal) / Ga (komal)",
        "character": "Serene, devotional, and contemplative morning mood.",
    },
    "BAGESHREE": {
        "name": "Bageshree",
        "thaat": "Kafi",
        "time": "Midnight (12 AM – 3 AM)",
        "vadi_samvadi": "Ma / Sa",
        "character": "Romantic, longing, and deeply expressive late-night raga.",
    },
    "BHAIRAVI": {
        "name": "Bhairavi",
        "thaat": "Bhairavi",
        "time": "Early morning / Finale of concerts",
        "vadi_samvadi": "Ma / Sa",
        "character": "Compassionate, devotional, using all four komal swaras.",
    },
    "BHOPALI": {
        "name": "Bhopali (Bhoop)",
        "thaat": "Kalyan",
        "time": "Early night (6 PM – 9 PM)",
        "vadi_samvadi": "Ga / Dha",
        "character": "Pentatonic (Audav) raga; peaceful, uplifting, and bright.",
    },
    "BIHAG": {
        "name": "Bihag",
        "thaat": "Bilawal",
        "time": "Night (9 PM – 12 AM)",
        "vadi_samvadi": "Ga / Ni",
        "character": "Graceful and romantic; prominently uses both Shuddha and Tivra Ma.",
    },
    "DARBARI": {
        "name": "Darbari Kanada",
        "thaat": "Asavari",
        "time": "Late night (12 AM – 3 AM)",
        "vadi_samvadi": "Re / Pa",
        "character": "Majestic, grave, and meditative with characteristic andolan on komal Ga.",
    },
    "JOG": {
        "name": "Jog",
        "thaat": "Kafi",
        "time": "Late night (12 AM – 3 AM)",
        "vadi_samvadi": "Ma / Sa",
        "character": "Bold pentatonic raga using both Shuddha Ga and komal Ga.",
    },
    "KHAMAJ": {
        "name": "Khamaj",
        "thaat": "Khamaj",
        "time": "Night (9 PM – 12 AM)",
        "vadi_samvadi": "Ga / Ni",
        "character": "Playful and lyrical; widely used in thumri and semi-classical forms.",
    },
    "MADHUVANTI": {
        "name": "Madhuvanti",
        "thaat": "Todi",
        "time": "Afternoon (3 PM – 6 PM)",
        "vadi_samvadi": "Pa / Sa",
        "character": "Sweet yet poignant afternoon raga combining komal Ga and Tivra Ma.",
    },
    "MALKAUNS": {
        "name": "Malkauns",
        "thaat": "Bhairavi",
        "time": "Midnight (12 AM – 3 AM)",
        "vadi_samvadi": "Ma / Sa",
        "character": "Deep, solemn pentatonic raga omitting Re and Pa.",
    },
    "MARU_BIHAG": {
        "name": "Maru Bihag",
        "thaat": "Kalyan",
        "time": "Night (9 PM – 12 AM)",
        "vadi_samvadi": "Ga / Ni",
        "character": "Rich and vibrant evening raga emphasizing Tivra Ma with touches of Shuddha Ma.",
    },
    "SARANG": {
        "name": "Brindavani Sarang",
        "thaat": "Kafi",
        "time": "Midday (12 PM – 3 PM)",
        "vadi_samvadi": "Re / Pa",
        "character": "Crisp, bright afternoon pentatonic raga omitting Ga and Dha.",
    },
    "SOHNI": {
        "name": "Sohni",
        "thaat": "Marwa",
        "time": "Pre-dawn (3 AM – 6 AM)",
        "vadi_samvadi": "Dha / Ga",
        "character": "Restless, yearning pre-dawn raga emphasizing the upper tetrachord.",
    },
    "YAMAN": {
        "name": "Yaman (Kalyan)",
        "thaat": "Kalyan",
        "time": "Early evening (6 PM – 9 PM)",
        "vadi_samvadi": "Ga / Ni",
        "character": "Foundational evening raga with Tivra Ma, evoking devotion and serenity.",
    },
}
