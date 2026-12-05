"""
Offline Academic LaTeX-to-HTML & Camera-Ready PDF Compiler + Overleaf ZIP Builder for TARKE.

1. Packages `latex_elsevier_Q1/` -> `Overleaf_Elsevier_Computers_and_Security_Q1.zip`
   and `latex_ieee_tifs_Q1/` -> `Overleaf_IEEE_TIFS_Q1.zip` with POSIX forward slashes.
2. Copies `fig1..fig6.png` into the conversation Artifact root directory for direct preview.
3. Compiles `main_elsevier.tex` + `references.bib` into a self-contained, zero-CDN
   Scopus Q1 camera-ready HTML (`TARKE_Scopus_Q1_Camera_Ready_Paper.html`) with embedded
   350-DPI figures, numbered BibTeX citations [1]-[45], resolved cross-references,
   algorithms, booktabs tables, and mathematical equations, then renders
   `TARKE_Scopus_Q1_Camera_Ready_Paper.pdf` via headless Microsoft Edge / Chrome.
"""

from __future__ import annotations

import base64
import html
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple


PKG_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_ROOT = PKG_DIR.parent
JISA_DIR = PKG_DIR / "latex_elsevier_JISA_Q1"
ELSEVIER_DIR = PKG_DIR / "latex_elsevier_Q1"
IEEE_DIR = PKG_DIR / "latex_ieee_tifs_Q1"
FIG_DIR = PKG_DIR / "figures"


def build_overleaf_zips() -> Tuple[Path, Path, Path]:
    """Create Overleaf-ready .zip archives with strict POSIX forward-slash relative paths."""
    z_jisa = PKG_DIR / "Overleaf_Elsevier_JISA_Q1.zip"
    z1 = PKG_DIR / "Overleaf_Elsevier_Computers_and_Security_Q1.zip"
    z2 = PKG_DIR / "Overleaf_IEEE_TIFS_Q1.zip"

    # Keep Elsevier C&S dir synchronized with the JISA manuscript
    shutil.copy2(JISA_DIR / "main_jisa.tex", ELSEVIER_DIR / "main_elsevier.tex")
    shutil.copy2(JISA_DIR / "references.bib", ELSEVIER_DIR / "references.bib")
    shutil.copy2(JISA_DIR / "highlights.tex", ELSEVIER_DIR / "highlights.tex")

    # Keep IEEE TIFS dir body and bibliography synchronized with JISA layout & prose
    shutil.copy2(JISA_DIR / "references.bib", IEEE_DIR / "references.bib")
    jisa_tex = (JISA_DIR / "main_jisa.tex").read_text(encoding="utf-8")
    ieee_tex = (IEEE_DIR / "main_ieee_tifs.tex").read_text(encoding="utf-8")
    sec1_marker = "% ==========================================================================\n% SECTION 1: INTRODUCTION"
    bib_jisa_marker = "\n\\bibliography{references}"
    bib_ieee_marker = "\n\\bibliographystyle{IEEEtran}"
    if sec1_marker in jisa_tex and bib_jisa_marker in jisa_tex and sec1_marker in ieee_tex and bib_ieee_marker in ieee_tex:
        jisa_body = jisa_tex.split(sec1_marker, 1)[1].rsplit(bib_jisa_marker, 1)[0]
        ieee_head = ieee_tex.split(sec1_marker, 1)[0]
        ieee_tail = bib_ieee_marker + ieee_tex.rsplit(bib_ieee_marker, 1)[1]
        (IEEE_DIR / "main_ieee_tifs.tex").write_text(ieee_head + sec1_marker + jisa_body + ieee_tail, encoding="utf-8")

    for src_dir, zip_path in [(JISA_DIR, z_jisa), (ELSEVIER_DIR, z1), (IEEE_DIR, z2)]:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(src_dir.rglob("*")):
                if file_path.is_file():
                    arcname = file_path.relative_to(src_dir).as_posix()
                    zf.write(file_path, arcname=arcname)
    return z_jisa, z1, z2


def stage_figures_to_artifact_root() -> List[Path]:
    """Copy PNG figures to ARTIFACT_ROOT so Markdown artifacts can embed them directly."""
    copied = []
    for png in sorted(FIG_DIR.glob("fig*.png")):
        dst = ARTIFACT_ROOT / png.name
        shutil.copy2(png, dst)
        copied.append(dst)
    return copied


def clean_bibtex_accents(val: str) -> str:
    rep = [
        (r"\"a", "ä"), (r"\"o", "ö"), (r"\"u", "ü"), (r"\"i", "ï"), (r"\"e", "ë"),
        (r"\'e", "é"), (r"\'a", "á"), (r"\'o", "ó"), (r"\'c", "ć"),
        (r"\^o", "ô"), (r"\^e", "ê"), (r"\~a", "ã"), (r"\~n", "ñ"),
        (r"\v{C}", "Č"), (r"\v{c}", "č"), (r"\v{s}", "š"),
        (r"\url", ""), (r"\&", "&"), (r"\_", "_"), ("--", "–"),
    ]
    v = val
    for a, b in rep:
        v = v.replace(a, b)
    return v


def parse_bibtex(bib_path: Path) -> Dict[str, Dict[str, str]]:
    """Parse BibTeX entries into key -> field dict."""
    raw = bib_path.read_text(encoding="utf-8")
    entries: Dict[str, Dict[str, str]] = {}
    pattern = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)
    matches = list(pattern.finditer(raw))
    for idx, m in enumerate(matches):
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        body = raw[start:end]
        fields: Dict[str, str] = {"_type": entry_type}
        for fm in re.finditer(r"(\w+)\s*=\s*(\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|\"[^\"]*\"|\d+)", body):
            fname = fm.group(1).lower()
            fval = fm.group(2).strip()
            if (fval.startswith("{") and fval.endswith("}")) or (
                fval.startswith('"') and fval.endswith('"')
            ):
                fval = fval[1:-1]
            fval = clean_bibtex_accents(fval)
            fval = re.sub(r"\s+", " ", fval).replace("{", "").replace("}", "")
            fields[fname] = fval.strip()
        entries[key] = fields
    return entries


def extract_braced(s: str, start_brace_idx: int) -> Tuple[str, int]:
    """Extract content inside balanced {...} starting at s[start_brace_idx] == '{'."""
    assert s[start_brace_idx] == "{"
    depth = 0
    i = start_brace_idx
    n = len(s)
    while i < n:
        if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
            depth += 1
        elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return s[start_brace_idx + 1 : i], i + 1
        i += 1
    return s[start_brace_idx + 1 :], n


MACRO_EXPAND = [
    (r"\Adv", r"\mathsf{Adv}"),
    (r"\DualPRF", r"\mathsf{DualPRF}"),
    (r"\Expand", r"\mathsf{Expand}"),
    (r"\Zeroize", r"\mathsf{Zeroize}"),
    (r"\AEAD", r"\mathsf{AEAD}"),
    (r"\PRF", r"\mathsf{PRF}"),
    (r"\KEM", r"\mathsf{KEM}"),
    (r"\Encaps", r"\mathsf{Encaps}"),
    (r"\Decaps", r"\mathsf{Decaps}"),
    (r"\KeyGen", r"\mathsf{KeyGen}"),
    (r"\Enc", r"\mathsf{Enc}"),
    (r"\Dec", r"\mathsf{Dec}"),
    (r"\MSB", r"\mathsf{MSB}"),
]

SPECIAL_PHRASES = [
    (r"\xleftarrow{\$}", " ←$ "),
    (r"\xrightarrow{\text{EtC}}", " →[EtC] "),
    (r"\xrightarrow{\AEAD.\Enc}", " →[AEAD] "),
    (r"\xrightarrow{\AEAD}", " →[AEAD] "),
    (r"\xleftarrow{\text{pt}}", " ←[pt] "),
    (r"\xleftarrow{H}", " ←[H] "),
    (r"\xleftarrow{\PRF}", " ←[PRF] "),
    (r"\stackrel{?}{=}", " ≟ "),
    (r"\mathrel{+}", "+"),
    (r"\not\perp", "⫫"),
    (r"\text{-}", "-"),
]

BACKSLASH_WORDS: Dict[str, str] = {
    "rightrightarrows": " ⇉ ",
    "leftarrow": " ← ",
    "rightarrow": " → ",
    "implies": " ⟹ ",
    "mapsto": " ↦ ",
    "to": " → ",
    "subsetneq": " ⊊ ",
    "subseteq": " ⊆ ",
    "subset": " ⊂ ",
    "setminus": " ∖ ",
    "cap": " ∩ ",
    "cup": " ∪ ",
    "notin": " ∉ ",
    "in": " ∈ ",
    "mid": " | ",
    "leq": " ≤ ",
    "le": " ≤ ",
    "geq": " ≥ ",
    "ge": " ≥ ",
    "neq": " ≠ ",
    "ne": " ≠ ",
    "ll": " ≪ ",
    "gg": " ≫ ",
    "approx": " ≈ ",
    "equiv": " ≡ ",
    "cong": " ≅ ",
    "sim": " ∼ ",
    "parallel": " ∥ ",
    "oplus": " ⊕ ",
    "bigoplus": "⨁",
    "times": "×",
    "cdot": "·",
    "pm": "±",
    "infty": "∞",
    "emptyset": "∅",
    "bot": "⊥",
    "top": "⊤",
    "partial": "∂",
    "sum": "∑",
    "prod": "∏",
    "min": "min",
    "max": "max",
    "sup": "sup",
    "ln": "ln",
    "log": "log",
    "det": "det",
    "Pr": "Pr",
    "dots": "…",
    "ldots": "…",
    "cdots": "⋯",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "eta": "η",
    "theta": "θ",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "chi": "χ",
    "omega": "ω",
    "varepsilon": "ε",
    "epsilon": "ϵ",
    "ell": "ℓ",
    "Delta": "Δ",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "lceil": "⌈",
    "rceil": "⌉",
    "lfloor": "⌊",
    "rfloor": "⌋",
    "dagger": "†",
    "ddagger": "‡",
    "S": "§",
    "star": "⋆",
    "Big": "",
    "big": "",
    "Bigg": "",
    "bigg": "",
    "left": "",
    "right": "",
    "quad": " &nbsp;&nbsp; ",
    "qquad": " &nbsp;&nbsp;&nbsp;&nbsp; ",
}


def render_math_html(expr: str) -> str:
    """Convert LaTeX math expression into clean offline HTML math without prefix collisions."""
    s = expr.strip()

    def _mat_repl(m: re.Match) -> str:
        inner = m.group(1).strip()
        rows = [r.strip() for r in inner.split(r"\\") if r.strip()]
        row_html = []
        for r in rows:
            cols = [render_math_html(c.strip()) for c in r.split("&")]
            row_html.append("<tr>" + "".join(f"<td>{c}</td>" for c in cols) + "</tr>")
        return f'<table class="inline-mat">{"".join(row_html)}</table>'

    s = re.sub(
        r"\\begin\{(?:b|bsmall)?matrix\}(.*?)\\end\{(?:b|bsmall)?matrix\}",
        _mat_repl,
        s,
        flags=re.DOTALL,
    )
    s = re.sub(r"\\uint\{(\d+)\}", r"\\mathsf{uint\1}", s)

    for src, dst in SPECIAL_PHRASES:
        s = s.replace(src, dst)
    for src, dst in MACRO_EXPAND:
        s = re.sub(re.escape(src) + r"(?![A-Za-z])", lambda _, d=dst: d, s)

    # Handle \frac{A}{B} and \binom{A}{B}
    for cmd, cls_name in [(r"\frac", "frac"), (r"\binom", "binom")]:
        while True:
            m_cmd = re.search(re.escape(cmd) + r"\s*\{", s)
            if not m_cmd:
                break
            idx = m_cmd.start()
            b1_start = s.find("{", idx)
            num, p1 = extract_braced(s, b1_start)
            while p1 < len(s) and s[p1].isspace():
                p1 += 1
            if p1 < len(s) and s[p1] == "{":
                den, p2 = extract_braced(s, p1)
                num_h = render_math_html(num)
                den_h = render_math_html(den)
                if cls_name == "frac":
                    repl = f'<span class="frac"><span class="num">{num_h}</span><span class="den">{den_h}</span></span>'
                else:
                    repl = f'<span class="binom">(<span class="frac no-bar"><span class="num">{num_h}</span><span class="den">{den_h}</span></span>)</span>'
                s = s[:idx] + repl + s[p2:]
            else:
                break

    # Handle font/accent wrappers inside math (including single-token \tilde x -> \tilde{x})
    s = re.sub(r"\\tilde\s+([A-Za-z])", r"\\tilde{\1}", s)
    s = re.sub(r"\\tilde([A-Za-z])", r"\\tilde{\1}", s)

    font_wrappers = [
        (r"\mathbb", "bb"),
        (r"\mathcal", "cal"),
        (r"\mathsf", "sf"),
        (r"\mathbf", "bf"),
        (r"\boldsymbol", "bf"),
        (r"\mathrm", "rm"),
        (r"\text", "rm"),
        (r"\texttt", "tt"),
        (r"\textit", "it"),
        (r"\widetilde", "tilde"),
        (r"\tilde", "tilde"),
        (r"\widehat", "hat"),
        (r"\hat", "hat"),
        (r"\bar", "bar"),
        (r"\sqrt", "sqrt"),
    ]
    changed = True
    while changed:
        changed = False
        for cmd, style in font_wrappers:
            m_fw = re.search(re.escape(cmd) + r"\s*\{", s)
            if m_fw:
                pos = m_fw.start()
                b_idx = s.find("{", pos)
                inner, end_p = extract_braced(s, b_idx)
                inner_h = render_math_html(inner)
                if style == "bb":
                    bb_map = {"F": "𝔽", "Z": "ℤ", "R": "ℝ", "N": "ℕ", "E": "𝔼"}
                    rep = bb_map.get(inner.strip(), f"<b>{inner_h}</b>")
                elif style == "sf":
                    rep = f'<span class="msf">{inner_h}</span>'
                elif style == "tt":
                    rep = f"<code>{inner_h}</code>"
                elif style == "bf":
                    rep = f"<b>{inner_h}</b>"
                elif style == "rm":
                    rep = f'<span class="mrm">{inner_h}</span>'
                elif style == "it":
                    rep = f"<i>{inner_h}</i>"
                elif style == "tilde":
                    rep = f"{inner_h}&#771;"
                elif style == "hat":
                    rep = f"{inner_h}&#770;"
                elif style == "bar":
                    rep = f'<span style="text-decoration:overline">{inner_h}</span>'
                elif style == "sqrt":
                    rep = f'√<span class="radicand">{inner_h}</span>'
                else:
                    rep = inner_h
                s = s[:pos] + rep + s[end_p:]
                changed = True

    # Replace backslash words safely using exact word match!
    def _bs_word_rep(m: re.Match) -> str:
        w = m.group(1)
        return BACKSLASH_WORDS.get(w, m.group(0))

    s = re.sub(r"\\([A-Za-z]+)", _bs_word_rep, s)

    s = (
        s.replace(r"\|", "‖")
        .replace(r"\middle|", " | ")
        .replace(r"\{", "&#123;")
        .replace(r"\}", "&#125;")
        .replace(r"\_", "_")
        .replace(r"\%", "%")
        .replace(r"\!", "")
        .replace(r"\,", " ")
        .replace(r"\;", " ")
        .replace(r"\ ", " ")
    )

    # Subscripts and superscripts with braces _{...} / ^{...}
    for sym, tag in [("_", "sub"), ("^", "sup")]:
        while sym + "{" in s:
            p = s.find(sym + "{")
            sub_c, end_p = extract_braced(s, p + 1)
            s = s[:p] + f"<{tag}>{render_math_html(sub_c)}</{tag}>" + s[end_p:]

    # Single-char or symbol subscripts/superscripts
    s = re.sub(r"_([A-Za-z0-9∗*+-ℓαβγδπμνκλ])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9∗*†‡§⋆′'-ℓαβγδπμνκλ])", r"<sup>\1</sup>", s)
    s = s.replace("{,}", ",")
    s = re.sub(r"\{([^{}<>]*)\}", r"\1", s)
    return s


def parse_sections_with_braces(text: str) -> List[Tuple[int, int, str, bool, str, str]]:
    """
    Find all \section(*) and \subsection(*) commands using balanced brace extraction.
    Returns list of (start_idx, end_idx, kind, is_star, title_raw, label_or_empty).
    """
    out = []
    for m in re.finditer(r"\\(section|subsection)(\*)?\s*\{", text):
        start_i = m.start()
        kind = m.group(1)
        is_star = m.group(2) == "*"
        brace_i = text.find("{", m.end() - 1)
        title_raw, after_i = extract_braced(text, brace_i)
        lbl = ""
        lm = re.match(r"\s*\\label\{([^}]+)\}", text[after_i:])
        if lm:
            lbl = lm.group(1)
            after_i += lm.end()
        out.append((start_i, after_i, kind, is_star, title_raw, lbl))
    return out


def build_html_and_pdf() -> Tuple[Path, Path | None]:
    tex = (JISA_DIR / "main_jisa.tex").read_text(encoding="utf-8")
    bib_db = parse_bibtex(JISA_DIR / "references.bib")

    cite_order: Dict[str, int] = {}
    for m in re.finditer(r"\\cite\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            kk = k.strip()
            if kk and kk not in cite_order:
                cite_order[kk] = len(cite_order) + 1
    for kk in bib_db:
        if kk not in cite_order:
            cite_order[kk] = len(cite_order) + 1

    labels: Dict[str, str] = {}
    lines_clean = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines()]
    body = "\n".join(lines_clean)

    title_m = re.search(r"\\title\{(.*?)\}", body, re.DOTALL)
    title_str = title_m.group(1).strip() if title_m else "TARKE"
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.DOTALL)
    abs_raw = abs_m.group(1).strip() if abs_m else ""
    kw_m = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", body, re.DOTALL)
    kw_raw = kw_m.group(1).replace(r"\sep", " · ").strip() if kw_m else ""

    main_start = body.find(r"\end{frontmatter}")
    main_body = body[main_start + len(r"\end{frontmatter}") :]
    main_body = main_body[: main_body.find(r"\bibliography{")]

    # First pass: index ALL section & subsection labels accurately
    sec_num = 0
    subsec_num = 0
    for _, _, kind, is_star, _, lbl in parse_sections_with_braces(main_body):
        if not is_star:
            if kind == "section":
                sec_num += 1
                subsec_num = 0
                num_s = str(sec_num)
            else:
                subsec_num += 1
                num_s = f"{sec_num}.{subsec_num}"
            if lbl:
                labels[lbl] = num_s

    fig_num = tab_num = alg_num = eq_num = 0
    thm_cnt = {"theorem": 0, "lemma": 0, "proposition": 0, "corollary": 0, "definition": 0, "remark": 0}
    for env_name, counter_ref in [
        ("figure\\*?", "fig"),
        ("table\\*?", "tab"),
        ("algorithm", "alg"),
        ("theorem", "theorem"),
        ("lemma", "lemma"),
        ("proposition", "proposition"),
        ("corollary", "corollary"),
        ("definition", "definition"),
        ("remark", "remark"),
    ]:
        for m in re.finditer(rf"\\begin\{{({env_name})\}}(.*?)\\end\{{\1\}}", main_body, re.DOTALL):
            content = m.group(2)
            if counter_ref == "fig":
                fig_num += 1
                cval = str(fig_num)
            elif counter_ref == "tab":
                tab_num += 1
                cval = str(tab_num)
            elif counter_ref == "alg":
                alg_num += 1
                cval = str(alg_num)
            else:
                thm_cnt[counter_ref] += 1
                cval = str(thm_cnt[counter_ref])
            for lm in re.finditer(r"\\label\{([^}]+)\}", content):
                labels[lm.group(1)] = cval

    for m in re.finditer(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", main_body, re.DOTALL):
        eq_type, content = m.group(1), m.group(2)
        if eq_type == "equation":
            eq_num += 1
            for lm in re.finditer(r"\\label\{([^}]+)\}", content):
                labels[lm.group(1)] = str(eq_num)
        else:
            for row in content.split(r"\\"):
                if r"\nonumber" not in row and row.strip():
                    eq_num += 1
                    for lm in re.finditer(r"\\label\{([^}]+)\}", row):
                        labels[lm.group(1)] = str(eq_num)

    INLINE_MATH_RE = re.compile(r"(?<!\\)\$((?:\\.|[^$\\])+)(?<!\\)\$")

    def format_inline_tex(txt: str) -> str:
        t = txt

        def _cite_rep(cm: re.Match) -> str:
            nums = sorted(cite_order.get(k.strip(), 0) for k in cm.group(1).split(",") if k.strip())
            links = ", ".join(f'<a href="#ref-{n}">{n}</a>' for n in nums)
            return f'<span class="cite">[{links}]</span>'

        t = re.sub(r"~?\\cite\{([^}]+)\}", _cite_rep, t)
        t = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f'({labels.get(m.group(1), "?")})', t)
        t = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), t)

        # Stash inline math safely (handles \$ inside math!)
        math_stash: List[str] = []

        def _stash_m(mm: re.Match) -> str:
            idx = len(math_stash)
            math_stash.append(f'<span class="math-inline">{render_math_html(mm.group(1))}</span>')
            return f"@@IMATH{idx}@@"

        t = INLINE_MATH_RE.sub(_stash_m, t)

        for cmd, tag in [
            (r"\textbf", "strong"),
            (r"\textit", "em"),
            (r"\emph", "em"),
            (r"\texttt", "code"),
            (r"\textsc", "span class='sc'"),
        ]:
            while True:
                m_c = re.search(re.escape(cmd) + r"\s*\{", t)
                if not m_c:
                    break
                p = m_c.start()
                b_i = t.find("{", p)
                inner, end_p = extract_braced(t, b_i)
                close_tag = tag.split()[0]
                t = t[:p] + f"<{tag}>{format_inline_tex(inner)}</{close_tag}>" + t[end_p:]

        t = (
            t.replace("``", "“")
            .replace("''", "”")
            .replace("---", "—")
            .replace("--", "–")
            .replace("~", "&nbsp;")
            .replace(r"\quad", "&nbsp;&nbsp;&nbsp;")
            .replace(r"\&", "&amp;")
            .replace(r"\%", "%")
            .replace(r"\_", "_")
            .replace(r"\$", "$")
            .replace(r"\;", " ")
            .replace(r"\,", " ")
            .replace(r"^\S", "<sup>§</sup>")
            .replace(r"\S", "§")
            .replace(r"^\dagger", "<sup>†</sup>")
            .replace(r"^\ddagger", "<sup>‡</sup>")
            .replace(r"^\star", "<sup>⋆</sup>")
            .replace("§Evaluated", "<sup>§</sup>Evaluated")
            .replace(r"{\"u}", "ü")
            .replace(r"{\v{C}}", "Č")
            .replace(r"\noindent", "")
            .replace(r"\medskip", "")
            .replace(r"\smallskip", "")
            .replace(r"\ ", " ")
        )
        for i, mhtml in enumerate(math_stash):
            t = t.replace(f"@@IMATH{i}@@", mhtml)
        return t

    blocks: List[str] = []

    def stash_block(html_str: str) -> str:
        idx = len(blocks)
        blocks.append(html_str)
        return f"\n\n@@BLOCK{idx}@@\n\n"

    # 1. Figures
    fig_idx = 0

    def render_figure(m: re.Match) -> str:
        nonlocal fig_idx
        fig_idx += 1
        content = m.group(2)
        gm = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", content)
        cap_p = content.find(r"\caption{")
        cap_txt = extract_braced(content, cap_p + len(r"\caption"))[0] if cap_p != -1 else ""
        img_html = ""
        if gm:
            stem = Path(gm.group(1)).stem
            png_file = FIG_DIR / f"{stem}.png"
            if png_file.exists():
                b64 = base64.b64encode(png_file.read_bytes()).decode("ascii")
                img_html = f'<img src="data:image/png;base64,{b64}" alt="{stem}" class="paper-fig-img"/>'
        return stash_block(
            f'<figure class="paper-figure">{img_html}'
            f'<figcaption><strong>Fig. {fig_idx}.</strong> {format_inline_tex(cap_txt)}</figcaption></figure>'
        )

    main_body = re.sub(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", render_figure, main_body, flags=re.DOTALL)

    # 2. Tables
    tab_idx = 0

    def render_table(m: re.Match) -> str:
        nonlocal tab_idx
        tab_idx += 1
        content = m.group(2)
        cap_p = content.find(r"\caption{")
        cap_txt = extract_braced(content, cap_p + len(r"\caption"))[0] if cap_p != -1 else ""
        tm = re.search(r"\\begin\{tabularx?\}(?:\{[^}]*\})?\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{tabularx?\}", content, re.DOTALL)
        rows_html = []
        footnotes = []
        if tm:
            tbody = tm.group(2)
            # Clean multirow and shortstack BEFORE splitting rows on \\!
            while r"\multirow{" in tbody:
                p = tbody.find(r"\multirow{")
                _, p1 = extract_braced(tbody, p + len(r"\multirow"))
                _, p2 = extract_braced(tbody, p1)
                val, p3 = extract_braced(tbody, p2)
                tbody = tbody[:p] + val + tbody[p3:]
            while r"\shortstack" in tbody:
                p = tbody.find(r"\shortstack")
                b_start = tbody.find("{", p)
                val, p3 = extract_braced(tbody, b_start)
                tbody = tbody[:p] + val.replace(r"\\", " ") + tbody[p3:]

            raw_rows = tbody.split(r"\\")
            in_head = True
            for rr in raw_rows:
                rr = rr.strip()
                if not rr:
                    continue
                if r"\midrule" in rr:
                    rr = rr.replace(r"\midrule", "").strip()
                    in_head = False
                rr = re.sub(r"\\(toprule|bottomrule|cmidrule\([^)]*\)\{[^}]*\})", "", rr).strip()
                if not rr:
                    continue
                if rr.startswith(r"\multicolumn") and "&" not in rr:
                    mc = re.search(r"\\multicolumn\{\d+\}\{[^}]*\}\{(.*)\}$", rr, re.DOTALL)
                    if mc:
                        fn_txt = re.sub(r"\\(scriptsize|tiny)\s*", "", mc.group(1))
                        footnotes.append(f'<div class="tab-fn">{format_inline_tex(fn_txt)}</div>')
                        continue
                rr = re.sub(r"\\scriptsize\{([^{}]*)\}", r"<small>\1</small>", rr)
                rr = rr.replace(r"\scriptsize", "")
                raw_cells = re.split(r"(?<!\\)&", rr)
                cell_tag = "th" if in_head else "td"
                rendered_cells = []
                for rc in raw_cells:
                    rc_s = rc.strip()
                    mcm = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", rc_s, re.DOTALL)
                    if mcm:
                        span_n = mcm.group(1)
                        rendered_cells.append(f'<{cell_tag} colspan="{span_n}" style="text-align:center">{format_inline_tex(mcm.group(2).strip())}</{cell_tag}>')
                    else:
                        if rc_s.startswith("{") and rc_s.endswith("}"):
                            rc_s = rc_s[1:-1]
                        rendered_cells.append(f"<{cell_tag}>{format_inline_tex(rc_s)}</{cell_tag}>")
                rows_html.append("<tr>" + "".join(rendered_cells) + "</tr>")
        fn_block = "".join(footnotes)
        return stash_block(
            f'<div class="paper-table-wrap"><div class="tab-caption"><strong>Table {tab_idx}.</strong> {format_inline_tex(cap_txt)}</div>'
            f'<table class="booktabs">{"".join(rows_html)}</table>{fn_block}</div>'
        )

    main_body = re.sub(r"\\begin\{(table\*?)\}(.*?)\\end\{\1\}", render_table, main_body, flags=re.DOTALL)

    # 3. Algorithms
    alg_idx = 0

    def render_algorithm(m: re.Match) -> str:
        nonlocal alg_idx
        alg_idx += 1
        content = m.group(1)
        cap_p = content.find(r"\caption{")
        cap_txt = extract_braced(content, cap_p + len(r"\caption"))[0] if cap_p != -1 else ""
        am = re.search(r"\\begin\{algorithmic\}(?:\[\d+\])?(.*?)\\end\{algorithmic\}", content, re.DOTALL)
        alg_lines = []
        line_no = 0
        indent = 0
        if am:
            for raw_ln in am.group(1).splitlines():
                ln = raw_ln.strip()
                if not ln:
                    continue
                comment_str = ""
                cm = re.search(r"\\Comment\{(.*)\}$", ln)
                if cm:
                    comment_str = f' <span class="alg-comment">▷ {format_inline_tex(cm.group(1))}</span>'
                    ln = ln[: cm.start()].strip()
                if ln.startswith((r"\EndFor", r"\EndWhile", r"\EndProcedure")):
                    indent = max(0, indent - 1)
                if ln.startswith(r"\Require"):
                    alg_lines.append(f'<div class="alg-meta"><strong>Input:</strong> {format_inline_tex(ln[8:].strip())}</div>')
                elif ln.startswith(r"\Ensure"):
                    alg_lines.append(f'<div class="alg-meta"><strong>Output:</strong> {format_inline_tex(ln[7:].strip())}</div>')
                elif ln.startswith(r"\Statex"):
                    alg_lines.append(f'<div class="alg-phase">{format_inline_tex(ln[7:].strip())}</div>')
                else:
                    line_no += 1
                    ln = re.sub(r"^\\State\s*", "", ln)
                    if ln.startswith(r"\Procedure{"):
                        proc_name, p1 = extract_braced(ln, len(r"\Procedure"))
                        proc_args, p2 = extract_braced(ln, p1)
                        arg_fmt = proc_args if "$" in proc_args else f"${proc_args}$"
                        ln = f"<strong>procedure</strong> <span class='sc'>{proc_name}</span>({arg_fmt})" + ln[p2:]
                    elif ln.startswith(r"\For{"):
                        for_cond, p1 = extract_braced(ln, len(r"\For"))
                        ln = f"<strong>for</strong> {for_cond} <strong>do</strong>" + ln[p1:]
                    elif ln.startswith(r"\While{"):
                        wh_cond, p1 = extract_braced(ln, len(r"\While"))
                        ln = f"<strong>while</strong> {wh_cond} <strong>do</strong>" + ln[p1:]
                    ln = (
                        ln.replace(r"\EndFor", "<strong>end for</strong>")
                        .replace(r"\EndWhile", "<strong>end while</strong>")
                        .replace(r"\EndProcedure", "<strong>end procedure</strong>")
                        .replace(r"\Return", "<strong>return</strong> ")
                    )
                    pad = "&nbsp;" * (indent * 4)
                    alg_lines.append(
                        f'<div class="alg-line"><span class="alg-ln">{line_no}:</span><span>{pad}{format_inline_tex(ln)}{comment_str}</span></div>'
                    )
                    if raw_ln.strip().startswith((r"\For", r"\While", r"\Procedure")):
                        indent += 1
        return stash_block(
            f'<div class="paper-alg"><div class="alg-title"><strong>Algorithm {alg_idx}:</strong> {format_inline_tex(cap_txt)}</div>'
            f'<div class="alg-body">{"".join(alg_lines)}</div></div>'
        )

    main_body = re.sub(r"\\begin\{algorithm\}\[[^\]]*\](.*?)\\end\{algorithm\}", render_algorithm, main_body, flags=re.DOTALL)

    # 4. Display Equations
    eq_idx = 0

    def render_display_eq(m: re.Match) -> str:
        nonlocal eq_idx
        env = m.group(1)
        inner = m.group(2).strip()
        inner = re.sub(r"\\begin\{aligned\}(.*?)\\end\{aligned\}", r"\1", inner, flags=re.DOTALL)
        inner = re.sub(r"\\label\{[^}]+\}", "", inner)
        if env in ("equation*", "align*"):
            clean = inner.replace("&", " ").replace(r"\\", "<br/>")
            return stash_block(f'<div class="eq-row"><div class="eq-math">{render_math_html(clean)}</div></div>')
        elif env == "equation":
            eq_idx += 1
            clean = inner.replace("&", " ").replace(r"\\", " ")
            return stash_block(
                f'<div class="eq-row"><div class="eq-math">{render_math_html(clean)}</div><div class="eq-num">({eq_idx})</div></div>'
            )
        else:
            out_rows = []
            for r in inner.split(r"\\"):
                r_s = r.strip()
                if not r_s:
                    continue
                has_nonum = r"\nonumber" in r_s
                r_s = r_s.replace(r"\nonumber", "").replace("&", " ")
                if not has_nonum:
                    eq_idx += 1
                    num_html = f'<div class="eq-num">({eq_idx})</div>'
                else:
                    num_html = '<div class="eq-num"></div>'
                out_rows.append(f'<div class="eq-row"><div class="eq-math">{render_math_html(r_s)}</div>{num_html}</div>')
            return stash_block("".join(out_rows))

    main_body = re.sub(
        r"\\begin\{(equation\*?|align\*?)\}(.*?)\\end\{\1\}",
        render_display_eq,
        main_body,
        flags=re.DOTALL,
    )

    # 5. Lists, Theorems, Proofs
    def convert_lists(txt: str) -> str:
        for lenv, htag in [("enumerate", "ol"), ("itemize", "ul")]:
            while f"\\begin{{{lenv}}}" in txt:
                p = txt.find(f"\\begin{{{lenv}}}")
                end_p = txt.find(f"\\end{{{lenv}}}", p)
                if end_p == -1:
                    break
                chunk = txt[p + len(f"\\begin{{{lenv}}}") : end_p]
                chunk = re.sub(r"^\[[^\]]*\]", "", chunk.strip())
                items = [it.strip() for it in re.split(r"\\item\s*", chunk) if it.strip()]
                li_html = "".join(f"<li>{format_inline_tex(it)}</li>" for it in items)
                txt = txt[:p] + f"<{htag} class='paper-list'>{li_html}</{htag}>" + txt[end_p + len(f"\\end{{{lenv}}}") :]
        return txt

    main_body = convert_lists(main_body)

    thm_idx = {"theorem": 0, "lemma": 0, "proposition": 0, "corollary": 0, "definition": 0, "remark": 0}
    thm_titles = {
        "theorem": "Theorem",
        "lemma": "Lemma",
        "proposition": "Proposition",
        "corollary": "Corollary",
        "definition": "Definition",
        "remark": "Remark",
    }
    for tname, tlabel in thm_titles.items():
        def _rep_thm(m: re.Match, tn: str = tname, tl: str = tlabel) -> str:
            thm_idx[tn] += 1
            opt = m.group(1) or ""
            body_t = re.sub(r"\\label\{[^}]+\}", "", m.group(2)).strip()
            head_extra = f" ({format_inline_tex(opt[1:-1])})" if opt else ""
            cls_extra = " thm-italic" if tn in ("theorem", "lemma", "proposition", "corollary") else ""
            return stash_block(
                f'<div class="thm-box{cls_extra}"><span class="thm-head">{tl} {thm_idx[tn]}{head_extra}.</span> {format_inline_tex(body_t)}</div>'
            )

        main_body = re.sub(
            rf"\\begin\{{{tname}\}}(\[[^\]]*\])?(.*?)\\end\{{{tname}\}}",
            _rep_thm,
            main_body,
            flags=re.DOTALL,
        )

    def _rep_proof(m: re.Match) -> str:
        body_p = m.group(1).strip()
        paras = [format_inline_tex(p.strip()) for p in re.split(r"\n\s*\n", body_p) if p.strip()]
        if paras:
            paras[-1] += ' <span class="qed">∎</span>'
        return stash_block('<div class="proof-box"><p><em>Proof.</em> ' + "</p><p>".join(paras) + "</p></div>")

    main_body = re.sub(r"\\begin\{proof\}(.*?)\\end\{proof\}", _rep_proof, main_body, flags=re.DOTALL)

    # 6. Sections & Subsections using balanced brace parser (handles arbitrary nested braces!)
    s_no = 0
    sub_no = 0
    sec_spans = parse_sections_with_braces(main_body)
    for start_i, end_i, kind, is_star, title_raw, _ in reversed(sec_spans):
        pass  # Count forward first, then replace backward
    numbered_headings: List[Tuple[int, int, str]] = []
    for start_i, end_i, kind, is_star, title_raw, _ in sec_spans:
        title_s = format_inline_tex(title_raw)
        if is_star:
            h_html = stash_block(f'<h2 class="sec-h2">{title_s}</h2>')
        elif kind == "section":
            s_no += 1
            sub_no = 0
            h_html = stash_block(f'<h2 class="sec-h2">{s_no}. {title_s}</h2>')
        else:
            sub_no += 1
            h_html = stash_block(f'<h3 class="sec-h3">{s_no}.{sub_no}. {title_s}</h3>')
        numbered_headings.append((start_i, end_i, h_html))

    for start_i, end_i, h_html in reversed(numbered_headings):
        main_body = main_body[:start_i] + h_html + main_body[end_i:]

    # Build paragraphs and recursively expand ALL nested @@BLOCK{k}@@ tokens!
    html_parts: List[str] = []
    for chunk in re.split(r"\n\s*\n", main_body):
        c = chunk.strip()
        if not c:
            continue
        bm = re.fullmatch(r"@@BLOCK(\d+)@@", c)
        if bm:
            html_parts.append(blocks[int(bm.group(1))])
        else:
            html_parts.append(f"<p>{format_inline_tex(c)}</p>")

    assembled_body = "\n".join(html_parts)
    while "@@BLOCK" in assembled_body:
        assembled_body = re.sub(
            r"@@BLOCK(\d+)@@",
            lambda m: blocks[int(m.group(1))],
            assembled_body,
        )

    # Clean empty <p></p> tags created around block expansions
    assembled_body = re.sub(r"<p>\s*</p>", "", assembled_body)

    sorted_refs = sorted(cite_order.items(), key=lambda kv: kv[1])
    ref_items = []
    for bkey, num in sorted_refs:
        entry = bib_db.get(bkey, {})
        authors = entry.get("author", "Unknown Author").replace(" and ", ", ")
        rtitle = entry.get("title", bkey)
        venue = (
            entry.get("journal")
            or entry.get("booktitle")
            or entry.get("howpublished")
            or entry.get("institution")
            or entry.get("series")
            or ""
        )
        year = entry.get("year", "")
        note = entry.get("note", "")
        doi = entry.get("doi", "")
        url = entry.get("url", "")
        tail = " ".join(
            x
            for x in [
                f"<i>{html.escape(venue)}</i>" if venue else "",
                f"({year})" if year else "",
                html.escape(note) if note else "",
            ]
            if x
        )
        link_str = (
            f" DOI: <code>{html.escape(doi)}</code>."
            if doi
            else (f' <span class="ref-url">{html.escape(url)}</span>' if url else "")
        )
        ref_items.append(
            f'<li id="ref-{num}"><span class="ref-num">[{num}]</span> '
            f'{html.escape(authors)}, &ldquo;{html.escape(rtitle)},&rdquo; {tail}.{link_str}</li>'
        )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title_str)}</title>
<style>
  @page {{
    size: A4;
    margin: 14mm 13mm 15mm 13mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", "Cambria", Georgia, serif;
    font-size: 9.6pt;
    line-height: 1.38;
    color: #111827;
    max-width: 210mm;
    margin: 0 auto;
    padding: 8mm 6mm;
    background: #ffffff;
  }}
  @media print {{
    body {{ padding: 0; max-width: none; }}
  }}
  .journal-banner {{
    border-top: 2.5px solid #0f172a;
    border-bottom: 1px solid #cbd5e1;
    padding: 5px 0;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    font-size: 8.5pt;
    color: #334155;
    font-family: Arial, Helvetica, sans-serif;
  }}
  h1.paper-title {{
    font-size: 16.5pt;
    line-height: 1.22;
    margin: 6px 0 8px 0;
    color: #0f172a;
    text-align: left;
  }}
  .authors {{
    font-size: 10.2pt;
    font-weight: bold;
    color: #1e293b;
    margin-bottom: 3px;
  }}
  .affils {{
    font-size: 8.5pt;
    font-style: italic;
    color: #475569;
    margin-bottom: 10px;
  }}
  .abstract-box {{
    border-top: 1px solid #94a3b8;
    border-bottom: 1px solid #94a3b8;
    background: #f8fafc;
    padding: 9px 12px;
    margin-bottom: 14px;
    font-size: 9.0pt;
    text-align: justify;
  }}
  .abstract-box h3 {{
    margin: 0 0 4px 0;
    font-size: 9.5pt;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #0f172a;
  }}
  .keywords {{
    margin-top: 6px;
    font-size: 8.6pt;
    color: #334155;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 6.5mm;
    text-align: justify;
  }}
  h2.sec-h2 {{
    font-size: 11.2pt;
    color: #0f172a;
    margin: 13px 0 5px 0;
    border-bottom: 0.8px solid #e2e8f0;
    padding-bottom: 2px;
    break-after: avoid;
  }}
  h3.sec-h3 {{
    font-size: 10.0pt;
    color: #1e293b;
    margin: 9px 0 4px 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 6.5px 0;
    orphans: 3;
    widows: 3;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.4pt;
    background: #f1f5f9;
    padding: 0 2px;
    border-radius: 2px;
  }}
  .sc {{ font-variant: small-caps; font-weight: 600; }}
  .cite a {{ color: #1d4ed8; text-decoration: none; }}
  .paper-figure, .paper-table-wrap {{
    margin: 9px 0;
    padding: 6px 7px;
    border: 1px solid #e2e8f0;
    background: #ffffff;
    break-inside: avoid;
    overflow-x: auto;
  }}
  .paper-fig-img {{
    width: 100%;
    max-height: 112mm;
    object-fit: contain;
    display: block;
    margin: 0 auto 5px auto;
  }}
  figcaption, .tab-caption {{
    font-size: 8.5pt;
    line-height: 1.32;
    color: #1e293b;
    text-align: justify;
  }}
  .tab-caption {{ margin-bottom: 5px; }}
  table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.7pt;
    line-height: 1.25;
  }}
  table.booktabs th {{
    border-top: 1.6px solid #0f172a;
    border-bottom: 1.0px solid #334155;
    padding: 3px 4px;
    background: #f8fafc;
    text-align: left;
    font-weight: bold;
  }}
  table.booktabs td {{
    padding: 2.5px 4px;
    border-bottom: 0.4px solid #e2e8f0;
    vertical-align: top;
  }}
  table.booktabs tr:last-child td {{
    border-bottom: 1.6px solid #0f172a;
  }}
  .tab-fn {{
    font-size: 7.4pt;
    color: #475569;
    margin-top: 3px;
  }}
  .paper-alg {{
    border-top: 1.5px solid #0f172a;
    border-bottom: 1.5px solid #0f172a;
    background: #f8fafc;
    margin: 8px 0;
    padding: 5px 7px;
    font-size: 8.1pt;
    break-inside: avoid;
  }}
  .alg-title {{
    border-bottom: 0.8px solid #64748b;
    padding-bottom: 3px;
    margin-bottom: 4px;
  }}
  .alg-line {{
    display: flex;
    gap: 5px;
    line-height: 1.32;
    text-align: left;
  }}
  .alg-ln {{
    min-width: 18px;
    color: #64748b;
    text-align: right;
    font-family: Consolas, monospace;
    font-size: 7.5pt;
  }}
  .alg-comment {{ color: #0f766e; font-style: italic; }}
  .alg-phase {{ font-weight: bold; margin-top: 3px; color: #0f172a; }}
  .thm-box {{
    background: #f8fafc;
    border-left: 2.5px solid #1e3a8a;
    padding: 5px 8px;
    margin: 7px 0;
    break-inside: avoid;
  }}
  .thm-italic {{ font-style: italic; }}
  .thm-italic .thm-head, .thm-italic code, .thm-italic .msf, .thm-italic .mrm, .thm-italic .eq-row {{ font-style: normal; }}
  .thm-head {{ font-weight: bold; color: #0f172a; }}
  .proof-box {{
    margin: 5px 0 8px 0;
    font-size: 9.1pt;
  }}
  .qed {{ float: right; font-weight: bold; }}
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5px 0;
    padding: 2px 4px;
    overflow-x: hidden;
  }}
  .eq-math {{
    flex: 1;
    text-align: center;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 9.0pt;
  }}
  .eq-num {{
    font-size: 8.4pt;
    color: #334155;
    margin-left: 6px;
  }}
  .math-inline {{
    font-family: "Cambria Math", "Times New Roman", serif;
  }}
  .msf {{ font-family: Arial, Helvetica, sans-serif; font-size: 0.91em; }}
  .mrm {{ font-style: normal; }}
  .radicand {{ border-top: 0.8px solid currentColor; padding-top: 1px; }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    font-size: 0.86em;
    margin: 0 2px;
  }}
  .frac .num {{ border-bottom: 0.8px solid currentColor; padding: 0 2px; }}
  .frac.no-bar .num {{ border-bottom: none; }}
  .frac .den {{ padding: 0 2px; }}
  table.inline-mat {{
    display: inline-table;
    vertical-align: middle;
    border-left: 1.2px solid #111;
    border-right: 1.2px solid #111;
    font-size: 0.85em;
    margin: 0 2px;
  }}
  table.inline-mat td {{ padding: 0 3px; text-align: center; }}
  .paper-list {{ margin: 4px 0 6px 0; padding-left: 17px; }}
  .paper-list li {{ margin-bottom: 3px; }}
  .ref-list {{
    list-style: none;
    padding-left: 0;
    font-size: 8.0pt;
    line-height: 1.3;
    text-align: left;
  }}
  .ref-list li {{ margin-bottom: 3.5px; padding-left: 22px; text-indent: -22px; }}
  .ref-num {{ font-weight: bold; color: #1e293b; }}
  .ref-url {{ word-break: break-all; color: #475569; }}
</style>
</head>
<body>
  <div class="journal-banner">
    <span><strong>Journal of Information Security and Applications (JISA, Elsevier)</strong> - Camera-Ready Manuscript (Scopus Q1, $0 APC Subscription Route)</span>
    <span>December 2026</span>
  </div>
  <h1 class="paper-title">{format_inline_tex(title_str)}</h1>
  <div class="authors">Abdulkader Hajjouz<sup>a,*</sup>, Manar Hajjouz<sup>b</sup></div>
  <div class="affils"><sup>a</sup>Faculty of Software Engineering and Computer Technology, ITMO University, Saint Petersburg, Russian Federation (hajjouz@itmo.ru) &nbsp;|&nbsp; <sup>b</sup>Faculty of Applied Informatics, ITMO University, Saint Petersburg, Russian Federation</div>
  <div class="abstract-box">
    <h3>Abstract</h3>
    <div>{format_inline_tex(abs_raw)}</div>
    <div class="keywords"><strong>Keywords:</strong> {format_inline_tex(kw_raw)}</div>
  </div>
  <div class="two-col">
    {assembled_body}
    <h2 class="sec-h2">References</h2>
    <ul class="ref-list">
      {"".join(ref_items)}
    </ul>
  </div>
</body>
</html>
"""
    html_out = PKG_DIR / "TARKE_JISA_Q1_Camera_Ready_Paper.html"
    html_out.write_text(full_html, encoding="utf-8")
    shutil.copy2(html_out, PKG_DIR / "TARKE_Scopus_Q1_Camera_Ready_Paper.html")

    pdf_out = PKG_DIR / "TARKE_JISA_Q1_Camera_Ready_Paper.pdf"
    tectonic_pdf = ARTIFACT_ROOT / "scratch" / "main_jisa.pdf"
    rendered_pdf: Path | None = None
    if tectonic_pdf.exists() and tectonic_pdf.stat().st_size > 100_000:
        shutil.copy2(tectonic_pdf, pdf_out)
        shutil.copy2(tectonic_pdf, PKG_DIR / "TARKE_Scopus_Q1_Camera_Ready_Paper.pdf")
        rendered_pdf = pdf_out
        return html_out, rendered_pdf

    browsers = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for br in browsers:
        if os.path.exists(br):
            cmd = [
                br,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_out}",
                html_out.as_uri(),
            ]
            subprocess.run(cmd, capture_output=True, text=True, timeout=45)
            if pdf_out.exists() and pdf_out.stat().st_size > 100_000:
                rendered_pdf = pdf_out
                shutil.copy2(pdf_out, PKG_DIR / "TARKE_Scopus_Q1_Camera_Ready_Paper.pdf")
                break
    return html_out, rendered_pdf


if __name__ == "__main__":
    zj, z1, z2 = build_overleaf_zips()
    print(f"[OK] Built Overleaf JISA ZIP: {zj.name} ({zj.stat().st_size / 1024:.1f} KB)")
    print(f"[OK] Built Overleaf C&S  ZIP: {z1.name} ({z1.stat().st_size / 1024:.1f} KB)")
    print(f"[OK] Built Overleaf TIFS ZIP: {z2.name} ({z2.stat().st_size / 1024:.1f} KB)")
    staged = stage_figures_to_artifact_root()
    print(f"[OK] Staged {len(staged)} PNG figures to Artifact root.")
    html_p, pdf_p = build_html_and_pdf()
    print(f"[OK] Built Camera-Ready HTML: {html_p.name} ({html_p.stat().st_size / 1024:.1f} KB)")
    if pdf_p is not None:
        print(f"[OK] Built Camera-Ready PDF : {pdf_p.name} ({pdf_p.stat().st_size / 1024:.1f} KB)")
