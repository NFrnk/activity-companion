"""Re-run recognition on all scanned photos and compare with the confirmed cards.

    python -m pipeline.scanner.evaluate [data/scans] [--exclude 38,39]

Reports wrong terms and card numbers, so changes to recognition can be checked against
everything scanned so far. Confirmed cards without a number are not counted for numbers.
"""

import argparse
from pathlib import Path

import cv2

from pipeline.scanner import storage
from pipeline.scanner.recognize import CardNotFoundError, recognize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scans_dir", nargs="?", type=Path, default=Path("data/scans"))
    parser.add_argument("--exclude", default="", help="comma-separated scan ids to skip")
    args = parser.parse_args()
    exclude = {int(s) for s in args.exclude.split(",") if s}

    terms_total = terms_ok = numbers_total = numbers_ok = failed = 0
    for card in storage.load_cards(args.scans_dir):
        if card.scan in exclude:
            continue
        photo = cv2.imread(str(storage.scan_path(args.scans_dir, card.scan, ".jpg")))
        try:
            result = recognize(photo)
        except CardNotFoundError as e:
            failed += 1
            print(f"scan {card.scan}: not recognised: {e}")
            continue
        for expected, got in zip(card.terms, result.terms, strict=True):
            terms_total += 1
            if expected.text == got.text:
                terms_ok += 1
            else:
                print(f"scan {card.scan} row {expected.row}: {got.text!r} != {expected.text!r}")
        if card.number is not None:
            numbers_total += 1
            if card.number == result.number:
                numbers_ok += 1
            else:
                print(f"scan {card.scan} number: {result.number} != {card.number}")
    print(
        f"terms {terms_ok}/{terms_total}, numbers {numbers_ok}/{numbers_total}, "
        f"not recognised {failed}"
    )


if __name__ == "__main__":
    main()
