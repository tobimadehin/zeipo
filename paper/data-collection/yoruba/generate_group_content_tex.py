import argparse
import os
import re
from typing import List, Optional, Tuple


_LATEX_SPECIAL_CHARS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def latex_escape(text: str) -> str:
    out: List[str] = []
    for ch in text:
        out.append(_LATEX_SPECIAL_CHARS.get(ch, ch))
    return "".join(out)


_PART_RE = re.compile(r"^%%\s*PART\s+([IVX]+)\s*:\s*(.+?)\s*$")
_SECTION_RE = re.compile(r"^%\s*((?:STATIC|DYNAMIC)\s+SECTION\s+[A-Z])\s*:\s*(.+?)\s*$")


def parse_row(line: str) -> Optional[Tuple[str, str, str, str]]:
    if "|" not in line:
        return None

    parts = [p.strip() for p in line.split("|")]
    if len(parts) < 4:
        return None

    sent_id = parts[0]
    yoruba = parts[1]
    english = parts[2]
    emotion = parts[3]
    return sent_id, yoruba, english, emotion


def format_subsection_title(section_label: str, rest: str) -> str:
    section_label_title = " ".join(w.capitalize() for w in section_label.split())

    rest_clean = rest.strip()
    return latex_escape(f"{section_label_title}: {rest_clean}")


def convert_clean_to_tex(clean_lines: List[str], source_name: str) -> str:
    out: List[str] = []
    out.append(f"% AUTO-GENERATED from {source_name}. Do not edit manually.\n")

    in_longtable = False

    def close_longtable() -> None:
        nonlocal in_longtable
        if in_longtable:
            out.append("\\end{longtable}\n\n")
            in_longtable = False

    def open_longtable() -> None:
        nonlocal in_longtable
        if not in_longtable:
            out.append("\\begin{longtable}{@{}p{3.5cm}p{10.5cm}@{}}\n")
            in_longtable = True

    for raw in clean_lines:
        line = raw.rstrip("\n")
        stripped = line.strip()

        if not stripped:
            continue

        part_match = _PART_RE.match(stripped)
        if part_match:
            close_longtable()
            numeral, title = part_match.groups()
            out.append(f"\\section*{{{latex_escape(f'Part {numeral}: {title.strip().title()}')}}}\n\n")
            continue

        section_match = _SECTION_RE.match(stripped)
        if section_match:
            close_longtable()
            section_label, rest = section_match.groups()
            out.append(f"\\subsection*{{{format_subsection_title(section_label, rest)}}}\n\n")
            open_longtable()
            continue

        if stripped.startswith("%"):
            continue

        row = parse_row(stripped)
        if row:
            open_longtable()
            sent_id, yoruba, english, emotion = row
            out.append(
                f"\\textbf{{{latex_escape(sent_id)}}} & \\textbf{{{latex_escape(yoruba)}}} \\\\\n"
            )
            out.append(f"& {latex_escape(english)} | {latex_escape(emotion)} \\\\[6pt]\n\n")

    close_longtable()
    return "".join(out)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=os.path.join(here, "group-01.clean.txt"),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(here, "group-01.content.tex"),
    )
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        clean_lines = f.readlines()

    rendered = convert_clean_to_tex(clean_lines, os.path.basename(args.input))

    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        f.write(rendered)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
