"""The languages the series covers, and the only facts about each that the code needs.

`script` is the prefix of the Unicode character names of the language's script (e.g. every
Tamil letter's name starts with "TAMIL"). Scoring uses it to count outputs in another script,
and the cleanup uses it to drop words in another script. Latin is always allowed too.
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

    def in_block(self, ch: str) -> bool:
        return self.block[0] <= ord(ch) <= self.block[1]


LANGUAGES: dict[str, Language] = {
    lang.name: lang
    for lang in (
        Language("tamil", "Tamil", "ta", "tamil", "TAMIL", (0x0B80, 0x0BFF)),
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
