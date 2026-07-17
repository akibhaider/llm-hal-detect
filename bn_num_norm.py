"""Bengali numeral normalization shared by all detector lanes.

Maps Bengali digits to ASCII and spelled-out Bengali numbers (e.g. আঠারশ' বত্রিশ)
to digit strings so that '১৮৩২', '1832' and 'আঠারশ বত্রিশ' all compare equal.
"""
import re

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

# Units 0-99 (Bengali has irregular forms for every value under 100)
_UNITS = {
    "শূন্য": 0, "এক": 1, "দুই": 2, "দু": 2, "তিন": 3, "চার": 4, "পাঁচ": 5,
    "ছয়": 6, "ছয়": 6, "সাত": 7, "আট": 8, "নয়": 9, "নয়": 9, "দশ": 10,
    "এগারো": 11, "এগার": 11, "বারো": 12, "বার": 12, "তেরো": 13, "তের": 13,
    "চৌদ্দ": 14, "পনেরো": 15, "পনের": 15, "ষোল": 16, "ষোলো": 16,
    "সতেরো": 17, "সতের": 17, "আঠারো": 18, "আঠার": 18, "উনিশ": 19,
    "বিশ": 20, "কুড়ি": 20, "একুশ": 21, "বাইশ": 22, "তেইশ": 23, "চব্বিশ": 24,
    "পঁচিশ": 25, "ছাব্বিশ": 26, "সাতাশ": 27, "আঠাশ": 28, "ঊনত্রিশ": 29, "উনত্রিশ": 29,
    "ত্রিশ": 30, "একত্রিশ": 31, "বত্রিশ": 32, "তেত্রিশ": 33, "চৌত্রিশ": 34,
    "পঁয়ত্রিশ": 35, "ছত্রিশ": 36, "সাঁইত্রিশ": 37, "আটত্রিশ": 38, "ঊনচল্লিশ": 39, "উনচল্লিশ": 39,
    "চল্লিশ": 40, "একচল্লিশ": 41, "বিয়াল্লিশ": 42, "তেতাল্লিশ": 43, "চুয়াল্লিশ": 44,
    "পঁয়তাল্লিশ": 45, "ছেচল্লিশ": 46, "সাতচল্লিশ": 47, "আটচল্লিশ": 48, "ঊনপঞ্চাশ": 49, "উনপঞ্চাশ": 49,
    "পঞ্চাশ": 50, "একান্ন": 51, "বায়ান্ন": 52, "তিপ্পান্ন": 53, "চুয়ান্ন": 54,
    "পঞ্চান্ন": 55, "ছাপ্পান্ন": 56, "সাতান্ন": 57, "আটান্ন": 58, "ঊনষাট": 59, "উনষাট": 59,
    "ষাট": 60, "একষট্টি": 61, "বাষট্টি": 62, "তেষট্টি": 63, "চৌষট্টি": 64,
    "পঁয়ষট্টি": 65, "ছেষট্টি": 66, "সাতষট্টি": 67, "আটষট্টি": 68, "ঊনসত্তর": 69, "উনসত্তর": 69,
    "সত্তর": 70, "একাত্তর": 71, "বাহাত্তর": 72, "তিয়াত্তর": 73, "চুয়াত্তর": 74,
    "পঁচাত্তর": 75, "ছিয়াত্তর": 76, "সাতাত্তর": 77, "আটাত্তর": 78, "ঊনআশি": 79, "উনআশি": 79, "ঊনাশি": 79,
    "আশি": 80, "একাশি": 81, "বিরাশি": 82, "তিরাশি": 83, "চুরাশি": 84,
    "পঁচাশি": 85, "ছিয়াশি": 86, "সাতাশি": 87, "আটাশি": 88, "ঊননব্বই": 89, "উননব্বই": 89,
    "নব্বই": 90, "একানব্বই": 91, "বিরানব্বই": 92, "তিরানব্বই": 93, "চুরানব্বই": 94,
    "পঁচানব্বই": 95, "ছিয়ানব্বই": 96, "সাতানব্বই": 97, "আটানব্বই": 98, "নিরানব্বই": 99,
}
# Multipliers. 'শ/শত' = hundred; হাজার, লক্ষ/লাখ, কোটি.
_MULT = {"শ": 100, "শত": 100, "হাজার": 1000, "লক্ষ": 100000, "লাখ": 100000, "কোটি": 10000000}

_TOKEN_RE = re.compile(r"[ঀ-৿]+|[0-9]+")


def _strip_quote(w: str) -> str:
    return w.strip("'’‘ʼ")


def words_to_number(tokens):
    """Parse a run of Bengali number words (possibly with year forms like
    আঠারশ বত্রিশ = 18*100+32) into an int, or None if not a number phrase."""
    total, current, seen = 0, 0, False
    for raw in tokens:
        w = _strip_quote(raw)
        # year-style compound: <unit>+শ suffix fused, e.g. আঠারশ, উনিশশ
        m = re.fullmatch(r"(.+?)(শো|শ)", w)
        if w in _UNITS:
            current += _UNITS[w]; seen = True
        elif w in _MULT:
            current = (current or 1) * _MULT[w]
            total += current; current = 0; seen = True
        elif m and m.group(1) in _UNITS:
            current += _UNITS[m.group(1)]
            current *= 100
            total += current; current = 0; seen = True
        elif w.isdigit():
            current += int(w); seen = True
        else:
            return None
    return total + current if seen else None


def normalize_numbers(text: str) -> str:
    """Bengali digits → ASCII; spelled-out number runs → digit strings."""
    text = str(text).translate(BN_DIGITS)
    out, run = [], []

    def flush():
        if run:
            n = words_to_number(run)
            out.append(str(n) if n is not None else " ".join(run))
            run.clear()

    for tok in re.findall(r"\S+", text):
        w = _strip_quote(tok).strip("।,;:.?!()\"")
        if w in _UNITS or w in _MULT or re.fullmatch(r"(.+?)(শো|শ)", w) and re.fullmatch(r"(.+?)(শো|শ)", w).group(1) in _UNITS:
            run.append(w)
        else:
            flush(); out.append(tok)
    flush()
    return " ".join(out)


def bn_tokens(text: str):
    """Bengali + ASCII-digit tokens after numeral normalization."""
    return _TOKEN_RE.findall(normalize_numbers(text))


if __name__ == "__main__":
    tests = [
        ("আঠারশ' বত্রিশ সালে", "1832"),
        ("১৯৭১ সালে", "1971"),
        ("দুই লক্ষ তেরো হাজার দুই শত", "213200"),
        ("প্রায় ৫৮ কিলোমিটার", "58"),
        ("পঁচিশ", "25"),
    ]
    for inp, want in tests:
        got = normalize_numbers(inp)
        print(f"{'OK ' if want in got else 'FAIL'} {inp!r} -> {got!r} (want {want})")
