"""Where gigatoken's ids differ from the HF tokenizer's: every non-ASCII code point, and the canonical compositions new in Unicode 16/17.

    HF_HOME=<hub cache> HF_HUB_OFFLINE=1 python unicode_parity.py <ucd dir> <model id or snapshot dir>...

<ucd dir> holds Unicode 17.0's UnicodeData.txt, DerivedAge.txt and CompositionExclusions.txt
(https://www.unicode.org/Public/17.0.0/ucd/). For each code point c from U+0080 to U+10FFFF, surrogates excluded, the
text "x{c}y {c}1 {c}{c}" is encoded both ways; each composition a+b=c is encoded as "x{a}{b}y {a}{b}" and "x{c}y".
"""

import importlib.metadata
import re
import sys
from pathlib import Path

import gigatoken
from transformers import AutoTokenizer

CHUNK = 100_000


def unicode_ages(ucd: Path) -> dict[int, tuple[int, ...]]:
    ages = {}
    for line in (ucd / "DerivedAge.txt").read_text().splitlines():
        match = re.match(r"([0-9A-F]+)(?:\.\.([0-9A-F]+))?\s*;\s*([\d.]+)", line)
        if match:
            age = tuple(map(int, match[3].split(".")))
            for code_point in range(int(match[1], 16), int(match[2] or match[1], 16) + 1):
                ages[code_point] = age
    return ages


def new_compositions(ucd: Path, ages: dict[int, tuple[int, ...]]) -> list[tuple[int, int, int]]:
    """(a, b, c) for every canonical pair a+b=c where a, b or c was assigned in Unicode 16.0 or later."""
    excluded = {
        int(m[1], 16) for m in re.finditer(r"^([0-9A-F]+)", (ucd / "CompositionExclusions.txt").read_text(), re.M)
    }
    pairs = []
    for line in (ucd / "UnicodeData.txt").read_text().splitlines():
        fields = line.split(";")
        code_point, decomposition = int(fields[0], 16), fields[5].split()
        if len(decomposition) == 2 and not decomposition[0].startswith("<") and code_point not in excluded:
            a, b = (int(part, 16) for part in decomposition)
            if max(ages.get(a, (0,)), ages.get(b, (0,)), ages.get(code_point, (0,))) >= (16, 0):
                pairs.append((a, b, code_point))
    return pairs


def diverging(tokenizer, encoder, texts: list[str]) -> list[int]:
    """Indices of ``texts`` whose ids differ between the HF tokenizer and gigatoken."""
    found = []
    for start in range(0, len(texts), CHUNK):
        chunk = texts[start : start + CHUNK]
        want = tokenizer(chunk, add_special_tokens=False)["input_ids"]
        got = encoder.encode_batch(chunk).to_list()
        found += [start + index for index, (w, g) in enumerate(zip(want, got, strict=True)) if w != g]
    return found


def main(ucd: Path, models: list[str]) -> None:
    ages = unicode_ages(ucd)
    pairs = new_compositions(ucd, ages)
    code_points = [cp for cp in range(0x80, 0x110000) if not 0xD800 <= cp <= 0xDFFF]
    versions = {name: importlib.metadata.version(name) for name in ("transformers", "tokenizers", "gigatoken")}
    print(f"versions {versions}; code points {len(code_points)}; new compositions {len(pairs)}")  # noqa: T201
    for model in models:
        tokenizer = AutoTokenizer.from_pretrained(model)
        encoder = gigatoken.Tokenizer(tokenizer)
        single = diverging(tokenizer, encoder, [f"x{chr(cp)}y {chr(cp)}1 {chr(cp) * 2}" for cp in code_points])
        composed = diverging(
            tokenizer,
            encoder,
            [f"x{chr(a)}{chr(b)}y {chr(a)}{chr(b)}" for a, b, _ in pairs] + [f"x{chr(c)}y" for *_, c in pairs],
        )
        cps = [code_points[index] for index in single]
        print(  # noqa: T201
            f"{model}: {len(cps)} code points diverge {[f'U+{cp:04X}' for cp in cps]}, all Unicode 16.0+: "
            f"{all(ages.get(cp, (0,)) >= (16, 0) for cp in cps)}; {len(composed)} of {2 * len(pairs)} composition texts diverge"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
