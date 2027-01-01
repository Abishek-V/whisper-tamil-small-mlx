"""The languages the series covers, and the only facts about each that the code needs.

`script` is the prefix of the Unicode character names of the language's script (e.g. every
Tamil letter's name starts with "TAMIL"). Scoring uses it to count outputs in another script,
and the cleanup uses it to drop words in another script. Latin is always allowed too.

`tokens_per_second` is the slope of the stable preset's token cap (24 + slope × seconds per
window). Scripts tokenise very differently in Whisper's vocabulary (per character, Telugu
takes about twice Tamil's tokens and Gujarati about three times), so the slope is set per
language from `iwm tokens`, and is None until measured: benchmarking refuses to run then.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    name: str  # lower case, as in file and folder names
    display: str  # for cards and reports
    code: str  # Whisper's language code
    folder: str  # the language's folder in ai4bharat/IndicVoices
    script: str  # Unicode character-name prefix of its script
    block: tuple[int, int]  # the script's main Unicode block (first, last code point)
    tokens_per_second: int | None = None  # the token cap's slope; None: not measured yet

    def in_block(self, ch: str) -> bool:
        return self.block[0] <= ord(ch) <= self.block[1]


LANGUAGES: dict[str, Language] = {
    lang.name: lang
    for lang in (
        # Tamil: references need a median 15.6 tokens/s; the Tamil medium release used 25.
        Language("tamil", "Tamil", "ta", "tamil", "TAMIL", (0x0B80, 0x0BFF), 25),
        Language("hindi", "Hindi", "hi", "hindi", "DEVANAGARI", (0x0900, 0x097F)),
        Language("telugu", "Telugu", "te", "telugu", "TELUGU", (0x0C00, 0x0C7F)),
        Language("kannada", "Kannada", "kn", "kannada", "KANNADA", (0x0C80, 0x0CFF)),
        Language("gujarati", "Gujarati", "gu", "gujarati", "GUJARATI", (0x0A80, 0x0AFF)),
    )
}


def get(name: str) -> Language:
    try:
        return LANGUAGES[name.lower()]
    except KeyError:
        raise KeyError(f"unknown language {name!r}; known: {', '.join(LANGUAGES)}") from None
