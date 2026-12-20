"""Does a term consist of real German words? Used to flag likely OCR errors for review.

A word is known if it is in the wordfreq vocabulary (above a minimum frequency, which keeps
out rare junk forms) or is a compound of known words, optionally with a linking element
(Fugen-s etc.). Tested on scanned cards: ~1 % of correct terms flagged, ~2/3 of OCR errors.
"""

import functools
import math
import re

MIN_ZIPF = 2.5  # wordfreq Zipf frequency; lower lets OCR garbage pass, higher flags real words
MIN_PART = 3  # shortest compound part
LINKING = ("es", "en", "s", "n")  # Fugenelemente, e.g. Arbeit-s-zimmer


class WordChecker:
    def __init__(self, vocabulary: set[str]) -> None:
        self.vocabulary = {w.casefold() for w in vocabulary}
        self._known = functools.lru_cache(maxsize=None)(self._known_uncached)

    @classmethod
    def german(cls) -> WordChecker:
        from wordfreq import get_frequency_dict

        frequencies = get_frequency_dict("de", wordlist="large")
        return cls({w for w, f in frequencies.items() if math.log10(f) + 9 >= MIN_ZIPF})

    def unknown_words(self, term: str) -> list[str]:
        """Words of the term that are neither known nor compounds of known words."""
        # Single letters (E-Bike, U-Bahn) can't be judged by a word list.
        words = [w for w in re.split(r"[\s\-]+", term) if sum(c.isalpha() for c in w) >= 2]
        return [w for w in words if not self._known(w.casefold())]

    def _known_uncached(self, word: str) -> bool:
        if word in self.vocabulary:
            return True
        for i in range(MIN_PART, len(word) - MIN_PART + 1):
            head, rest = word[:i], word[i:]
            heads = [head] + [head[: -len(s)] for s in LINKING if head.endswith(s)]
            if any(len(h) >= MIN_PART and h in self.vocabulary for h in heads) and self._known(
                rest
            ):
                return True
        return False
