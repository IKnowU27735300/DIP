"""
Professional Academic PDF Generator for Weekly Progress Reports (Week 1 - Week 7).
Course: DSC4019 - Digital Image Processing Mini Project | M.Tech Data Science
Student: Anish Inamadar

Converts Markdown weekly reports into university-grade A4 PDF documents using
semantic academic HTML5 + print CSS (@page running headers/footers) and
headless Chromium rendering, followed by PyMuPDF verification.
"""

import html
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

import fitz  # PyMuPDF

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


LATEX_SYMBOLS = [
    (r"\\leftrightarrow(?![a-zA-Z])", "↔"),
    (r"\\rightarrow(?![a-zA-Z])", "→"),
    (r"\\times(?![a-zA-Z])", "×"),
    (r"\\cdot(?![a-zA-Z])", "·"),
    (r"\\le(?![a-zA-Z])", "≤"),
    (r"\\ge(?![a-zA-Z])", "≥"),
    (r"\\approx(?![a-zA-Z])", "≈"),
    (r"\\in(?![a-zA-Z])", "∈"),
    (r"\\sum(?![a-zA-Z])", "∑"),
    (r"\\exp(?![a-zA-Z])", "exp"),
    (r"\\log(?![a-zA-Z])", "log"),
    (r"\\sin(?![a-zA-Z])", "sin"),
    (r"\\arctan(?![a-zA-Z])", "arctan"),
    (r"\\min(?![a-zA-Z])", "min"),
    (r"\\max(?![a-zA-Z])", "max"),
    (r"\\circ(?![a-zA-Z])", "°"),
    (r"\\ominus(?![a-zA-Z])", "⊖"),
    (r"\\oplus(?![a-zA-Z])", "⊕"),
    (r"\\bullet(?![a-zA-Z])", "●"),
    (r"\\sigma(?![a-zA-Z])", "σ"),
    (r"\\mu(?![a-zA-Z])", "μ"),
    (r"\\omega(?![a-zA-Z])", "ω"),
    (r"\\alpha(?![a-zA-Z])", "α"),
    (r"\\beta(?![a-zA-Z])", "β"),
    (r"\\gamma(?![a-zA-Z])", "γ"),
    (r"\\theta(?![a-zA-Z])", "θ"),
    (r"\\phi(?![a-zA-Z])", "φ"),
    (r"\\Phi(?![a-zA-Z])", "Φ"),
    (r"\\pi(?![a-zA-Z])", "π"),
    (r"\\Delta(?![a-zA-Z])", "Δ"),
    (r"\\quad(?![a-zA-Z])", "&emsp;"),
    (r"\\,", "&thinsp;"),
    (r"\\;", " "),
    (r"\\", ""),
]


def clean_emojis(text: str) -> str:
    """Strips casual chat emojis so PDF headings remain strictly formal."""
    for emo in ["📌", "💬", "🔍", "📊", "🎓", "📁", "📅", "✅", "🔬", "🦴", "✨", "🌐", "✂️", "🧠", "📏"]:
        text = text.replace(emo, "")
    return re.sub(r"\s{2,}", " ", text).strip()


def _find_matching_brace(s: str, open_idx: int) -> int:
    """Returns the index of the '}' matching '{' at open_idx, or -1 if unmatched."""
    if open_idx < 0 or open_idx >= len(s) or s[open_idx] != "{":
        return -1
    depth = 0
    for idx in range(open_idx, len(s)):
        if s[idx] == "{":
            depth += 1
        elif s[idx] == "}":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _replace_cmd_1arg(s: str, cmd: str, formatter) -> str:
    """Replaces all occurrences of \\cmd{arg} (supporting nested braces)."""
    token = f"\\{cmd}{{"
    while True:
        pos = s.find(token)
        if pos == -1:
            break
        open_b = pos + len(token) - 1
        close_b = _find_matching_brace(s, open_b)
        if close_b == -1:
            break
        inner = s[open_b + 1 : close_b]
        s = s[:pos] + formatter(inner) + s[close_b + 1 :]
    return s


def _replace_cmd_2args(s: str, cmd: str, formatter) -> str:
    """Replaces all occurrences of \\cmd{a}{b} (supporting nested braces)."""
    token = f"\\{cmd}{{"
    while True:
        pos = s.find(token)
        if pos == -1:
            break
        open1 = pos + len(token) - 1
        close1 = _find_matching_brace(s, open1)
        if close1 == -1:
            break
        j = close1 + 1
        while j < len(s) and s[j].isspace():
            j += 1
        if j >= len(s) or s[j] != "{":
            break
        close2 = _find_matching_brace(s, j)
        if close2 == -1:
            break
        arg1 = s[open1 + 1 : close1]
        arg2 = s[j + 1 : close2]
        s = s[:pos] + formatter(arg1, arg2) + s[close2 + 1 :]
    return s


def format_math_expr(expr: str, block: bool = False) -> str:
    """Converts LaTeX expressions into crisp HTML/Unicode mathematical typography."""
    s = html.escape(expr.strip())

    # Strip \left and \right sizing delimiters BEFORE symbol rules like \le
    s = re.sub(r"\\left\s*([(\[|])", r"\1", s)
    s = re.sub(r"\\right\s*([)\]|])", r"\1", s)
    s = re.sub(r"\\(?:left|right)\s*\.", "", s)
    s = re.sub(r"\\(?:left|right)(?![a-zA-Z])", "", s)

    # Render upright text blocks and square roots cleanly
    s = _replace_cmd_1arg(s, "text", lambda inner: f'<span class="math-text">{inner}</span>')
    s = _replace_cmd_1arg(s, "sqrt", lambda inner: f"√({inner})")

    # Replace \frac{A}{B} supporting arbitrary nested braces
    if block:
        s = _replace_cmd_2args(
            s,
            "frac",
            lambda a, b: f'<span class="frac"><span class="frac-num">{a}</span><span class="frac-den">{b}</span></span>',
        )
    else:
        s = _replace_cmd_2args(s, "frac", lambda a, b: f"({a}) / ({b})")

    for pat, rep in LATEX_SYMBOLS:
        s = re.sub(pat, rep, s)

    # Superscripts and subscripts with balanced braces (e.g. _{b}, _{\text{target}}, ^2)
    while True:
        m = re.search(r"([_^])\{", s)
        if not m:
            break
        open_b = m.end() - 1
        close_b = _find_matching_brace(s, open_b)
        if close_b == -1:
            break
        tag = "sup" if m.group(1) == "^" else "sub"
        inner = s[open_b + 1 : close_b]
        s = s[: m.start()] + f"<{tag}>{inner}</{tag}>" + s[close_b + 1 :]

    s = re.sub(r"\^([A-Za-z0-9*]+)", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9]+)", r"<sub>\1</sub>", s)
    s = s.replace("{", "").replace("}", "")
    return f'<span class="math">{s}</span>'


def format_inline(text: str) -> str:
    """Formats inline Markdown (math, bold, italic, code) safely into HTML."""
    # Protect inline math $...$ first
    math_tokens: List[str] = []

    def _repl_math(m):
        idx = len(math_tokens)
        math_tokens.append(format_math_expr(m.group(1)))
        return f"@@MATH{idx}@@"

    s = re.sub(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", _repl_math, text)
    s = clean_emojis(s)

    # Protect inline code `...`
    code_tokens: List[str] = []

    def _repl_code(m):
        idx = len(code_tokens)
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"@@CODE{idx}@@"

    s = re.sub(r"`([^`]+)`", _repl_code, s)
    s = html.escape(s)

    # Links [label](url)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<span class="link-text">\1</span>', s)
    # Bold + italic
    s = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)

    for idx, tok in enumerate(code_tokens):
        s = s.replace(f"@@CODE{idx}@@", tok)
    for idx, tok in enumerate(math_tokens):
        s = s.replace(f"@@MATH{idx}@@", tok)
    return s


def parse_markdown_to_html(md_text: str) -> Tuple[str, List[Tuple[str, str]], str]:
    """Parses a weekly Markdown report into title, metadata pairs, and body HTML."""
    lines = md_text.splitlines()
    title = "Weekly Progress Report"
    meta_pairs: List[Tuple[str, str]] = []
    body_parts: List[str] = []

    i = 0
    # Parse header block until first '---'
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("# "):
            title = clean_emojis(line[2:].strip())
            i += 1
            continue
        if line == "---":
            i += 1
            break
        m = re.match(r"^\*\*([^:]+):\*\*\s*(.+)$", line)
        if m:
            k = clean_emojis(m.group(1).strip())
            v = format_inline(m.group(2).strip())
            meta_pairs.append((k, v))
        i += 1

    in_ul = False
    in_ol = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            body_parts.append("</ul>")
            in_ul = False
        if in_ol:
            body_parts.append("</ol>")
            in_ol = False

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if not stripped:
            close_lists()
            i += 1
            continue

        if stripped == "---":
            close_lists()
            body_parts.append('<hr class="section-divider">')
            i += 1
            continue

        # Display Math block $$ ... $$
        if stripped.startswith("$$"):
            close_lists()
            if stripped.endswith("$$") and len(stripped) > 4:
                expr = stripped[2:-2]
                i += 1
            else:
                buf = [stripped[2:]]
                i += 1
                while i < len(lines) and "$$" not in lines[i]:
                    buf.append(lines[i])
                    i += 1
                if i < len(lines):
                    buf.append(lines[i].replace("$$", ""))
                    i += 1
                expr = " ".join(buf)
            body_parts.append(f'<div class="math-block">{format_math_expr(expr, block=True)}</div>')
            continue

        # Headings
        if stripped.startswith("## "):
            close_lists()
            h_txt = format_inline(stripped[3:])
            body_parts.append(f"<h2>{h_txt}</h2>")
            i += 1
            continue
        if stripped.startswith("### "):
            close_lists()
            h_txt = format_inline(stripped[4:])
            body_parts.append(f"<h3>{h_txt}</h3>")
            i += 1
            continue

        # Blockquote (Talk Track or Viva Answer)
        if stripped.startswith(">"):
            close_lists()
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                ql = lines[i].strip().lstrip(">").strip()
                if ql:
                    q_lines.append(ql)
                i += 1
            raw_quote = "\n".join(q_lines)
            joined = format_inline(raw_quote).replace("\n", "<br>")
            is_answer = joined.startswith("<strong>Answer:")
            cls = "callout viva-answer" if is_answer else "callout talk-track"
            label = "Model Viva Response" if is_answer else "30-Second Faculty Briefing Script"
            body_parts.append(f'<div class="{cls}"><div class="callout-label">{label}</div><div class="callout-body">{joined}</div></div>')
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            close_lists()
            headers = [format_inline(c.strip()) for c in stripped.strip("|").split("|")]
            i += 2  # skip header and separator
            rows_html = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [format_inline(c.strip()) for c in lines[i].strip().strip("|").split("|")]
                tds = "".join(f"<td>{c}</td>" for c in cells)
                rows_html.append(f"<tr>{tds}</tr>")
                i += 1
            ths = "".join(f"<th>{h}</th>" for h in headers)
            body_parts.append(f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>')
            continue

        # Unordered list (- or nested spaces - )
        ul_match = re.match(r"^(\s*)[-*]\s+(.+)$", raw)
        if ul_match:
            indent_len = len(ul_match.group(1))
            if in_ol:
                body_parts.append("</ol>")
                in_ol = False
            if not in_ul:
                cls_attr = ' class="nested-ul"' if indent_len >= 2 else ""
                body_parts.append(f"<ul{cls_attr}>")
                in_ul = True
            body_parts.append(f"<li>{format_inline(ul_match.group(2))}</li>")
            i += 1
            continue

        # Ordered list (1. ...)
        ol_match = re.match(r"^\s*(\d+)\.\s+(.+)$", raw)
        if ol_match:
            if in_ul:
                body_parts.append("</ul>")
                in_ul = False
            if not in_ol:
                start_num = int(ol_match.group(1))
                start_attr = f' start="{start_num}"' if start_num != 1 else ""
                body_parts.append(f"<ol{start_attr}>")
                in_ol = True
            body_parts.append(f"<li>{format_inline(ol_match.group(2))}</li>")
            i += 1
            continue

        close_lists()
        body_parts.append(f"<p>{format_inline(stripped)}</p>")
        i += 1

    close_lists()
    return title, meta_pairs, "\n".join(body_parts)


def build_html_document(week_label: str, title: str, meta_pairs: List[Tuple[str, str]], body_html: str) -> str:
    """Wraps parsed report sections in executive university A4 print CSS."""
    meta_cards = "".join(
        f'<div class="meta-cell"><span class="meta-k">{html.escape(k)}</span><span class="meta-v">{v}</span></div>'
        for k, v in meta_pairs
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{html.escape(title)}</title>
<style>
  @page {{
    size: A4;
    margin: 20mm 16mm 18mm 16mm;
    @top-left {{
      content: "DSC4019 Digital Image Processing | OrthoScan AI";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8pt;
      color: #64748b;
      border-bottom: 0.5pt solid #cbd5e1;
      padding-bottom: 4pt;
    }}
    @top-right {{
      content: "{html.escape(week_label)}";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8pt;
      font-weight: 600;
      color: #1e3a8a;
      border-bottom: 0.5pt solid #cbd5e1;
      padding-bottom: 4pt;
    }}
    @bottom-left {{
      content: "Anish Inamadar (M.Tech Data Science) | Bone Fracture Dataset - Tibia & Fibula";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.5pt;
      font-weight: 600;
      color: #334155;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}

  * {{
    box-sizing: border-box;
  }}

  body {{
    font-family: "Segoe UI", "Calibri", Arial, sans-serif;
    color: #1e293b;
    font-size: 9.8pt;
    line-height: 1.52;
    margin: 0;
    padding: 0;
  }}

  .cover-banner {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    color: #ffffff;
    padding: 18pt 20pt;
    border-radius: 8pt;
    margin-bottom: 12pt;
    border-bottom: 3pt solid #10b981;
  }}

  .banner-kicker {{
    font-size: 8pt;
    text-transform: uppercase;
    letter-spacing: 1.2pt;
    color: #93c5fd;
    font-weight: 700;
    margin-bottom: 4pt;
  }}

  .cover-banner h1 {{
    font-size: 16.5pt;
    font-weight: 700;
    margin: 0 0 4pt 0;
    line-height: 1.25;
    color: #ffffff;
  }}

  .banner-sub {{
    font-size: 9.5pt;
    color: #e2e8f0;
    margin: 0;
  }}

  .meta-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6pt 12pt;
    background: #f8fafc;
    border: 1pt solid #e2e8f0;
    border-left: 3.5pt solid #1e3a8a;
    border-radius: 5pt;
    padding: 9pt 12pt;
    margin-bottom: 14pt;
  }}

  .meta-cell {{
    display: flex;
    flex-direction: column;
  }}

  .meta-k {{
    font-size: 7.2pt;
    text-transform: uppercase;
    letter-spacing: 0.4pt;
    color: #64748b;
    font-weight: 700;
  }}

  .meta-v {{
    font-size: 9pt;
    color: #0f172a;
    font-weight: 600;
  }}

  h2 {{
    font-size: 12.2pt;
    color: #0f172a;
    border-bottom: 1.5pt solid #1e3a8a;
    padding-bottom: 3pt;
    margin: 14pt 0 7pt 0;
    page-break-after: avoid;
    break-after: avoid;
  }}

  h3 {{
    font-size: 10.3pt;
    color: #1e3a8a;
    margin: 10pt 0 4pt 0;
    page-break-after: avoid;
    break-after: avoid;
  }}

  p {{
    margin: 0 0 6pt 0;
  }}

  ul, ol {{
    margin: 3pt 0 8pt 0;
    padding-left: 16pt;
  }}

  ul.nested-ul {{
    margin: 2pt 0 6pt 0;
    padding-left: 28pt;
  }}

  li {{
    margin-bottom: 3.5pt;
  }}

  code {{
    font-family: "Consolas", "JetBrains Mono", monospace;
    font-size: 8.6pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1pt 4pt;
    border-radius: 3pt;
    border: 0.5pt solid #e2e8f0;
  }}

  .math {{
    font-family: "Cambria Math", "Georgia", serif;
    font-style: italic;
    color: #0f172a;
  }}

  .math-text {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-style: normal;
    font-weight: 500;
  }}

  .frac {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    margin: 0 3pt;
    font-size: 92%;
    line-height: 1.15;
  }}

  .frac-num {{
    border-bottom: 0.8pt solid #0f172a;
    padding: 0 3pt 1.5pt 3pt;
  }}

  .frac-den {{
    padding: 1.5pt 3pt 0 3pt;
  }}

  .math-block {{
    background: #f8fafc;
    border: 0.8pt solid #cbd5e1;
    border-radius: 5pt;
    padding: 8pt 12pt;
    margin: 8pt 0;
    text-align: center;
    font-size: 10.5pt;
    page-break-inside: avoid;
    break-inside: avoid;
  }}

  .callout {{
    border-radius: 6pt;
    padding: 9pt 12pt;
    margin: 8pt 0 10pt 0;
    page-break-inside: avoid;
    break-inside: avoid;
  }}

  .talk-track {{
    background: #ecfdf5;
    border: 1pt solid #a7f3d0;
    border-left: 4pt solid #059669;
  }}

  .talk-track .callout-label {{
    color: #065f46;
    font-size: 7.8pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    margin-bottom: 3pt;
  }}

  .viva-answer {{
    background: #eff6ff;
    border: 1pt solid #bfdbfe;
    border-left: 4pt solid #2563eb;
  }}

  .viva-answer .callout-label {{
    color: #1e40af;
    font-size: 7.5pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    margin-bottom: 2pt;
  }}

  .callout-body {{
    font-size: 9.4pt;
    line-height: 1.5;
  }}

  .table-wrap {{
    margin: 8pt 0 12pt 0;
    page-break-inside: avoid;
    break-inside: avoid;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.6pt;
  }}

  th {{
    background: #1e3a8a;
    color: #ffffff;
    text-align: left;
    padding: 6pt 8pt;
    font-weight: 600;
    border: 0.6pt solid #1e3a8a;
  }}

  td {{
    padding: 5.5pt 8pt;
    border: 0.6pt solid #cbd5e1;
    vertical-align: top;
  }}

  tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}

  .section-divider {{
    border: none;
    border-top: 0.8pt solid #e2e8f0;
    margin: 10pt 0;
  }}

  .link-text {{
    color: #1d4ed8;
    font-weight: 500;
  }}
</style>
</head>
<body>
  <div class="cover-banner">
    <div class="banner-kicker">DSC4019 — Digital Image Processing | M.Tech Data Science Mini Project</div>
    <h1>{html.escape(title)}</h1>
    <p class="banner-sub">AI-Based Intelligent Image Processing &amp; Analysis System (OrthoScan AI)</p>
  </div>

  <div class="meta-grid">
    {meta_cards}
  </div>

  <div class="report-body">
    {body_html}
  </div>
</body>
</html>
"""


def render_html_to_pdf(html_str: str, pdf_path: Path) -> None:
    browser = CHROME_EXE if CHROME_EXE.exists() else EDGE_EXE
    if not browser.exists():
        raise RuntimeError("Neither Google Chrome nor Microsoft Edge was found for PDF rendering.")

    with tempfile.TemporaryDirectory() as tmpdir:
        html_file = Path(tmpdir) / "report.html"
        html_file.write_text(html_str, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            html_file.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f"Browser PDF generation failed: {res.stderr}")


def main():
    print("=" * 70)
    print("Generating Professional Academic PDFs for Weekly Reports (Week 1 - 7)")
    print("=" * 70)

    for wk in range(1, 8):
        md_path = REPORTS_DIR / f"Week {wk}.md"
        pdf_path = REPORTS_DIR / f"Week {wk}.pdf"
        if not md_path.exists():
            print(f"[SKIP] Missing {md_path}")
            continue

        md_text = md_path.read_text(encoding="utf-8")
        title, meta_pairs, body_html = parse_markdown_to_html(md_text)
        week_label = "Final Delivery" if wk == 7 else f"Week {wk} Report"
        html_doc = build_html_document(week_label, title, meta_pairs, body_html)
        render_html_to_pdf(html_doc, pdf_path)

        with fitz.open(pdf_path) as doc:
            pages = len(doc)
        size_kb = round(pdf_path.stat().st_size / 1024.0, 1)
        print(f"[OK] {pdf_path.name:12s} | {pages} pages | {size_kb:6.1f} KB")


if __name__ == "__main__":
    main()
