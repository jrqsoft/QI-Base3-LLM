#!/usr/bin/env python3
"""
QI-Base3-LLM / QI Assistant — Universal Technical Manual Injector (pdf2qi.py)

Reads massive technical manuals (PDF — even 5,000+ page ARM Architecture Reference
Manuals — as well as Markdown and TXT files) page-by-page with low RAM footprint,
extracts structured technical sections/instructions with exact page citations, and
outputs a QI-Certification-compatible JSON pack ready for 1-tap "Importar JSON"
inside QI Assistant Android (v0.2.4+) or TiozaoDB (.tdbl) ingestion.

Usage:
  python3 tools/pdf2qi.py manual_arm64.pdf --area "ARM64" --subarea "Cortex Reference" --out arm64_pack.json
  python3 tools/pdf2qi.py notes.md --area "C11" --out c11_pack.json
  python3 tools/pdf2qi.py manual.pdf --llm-url http://127.0.0.1:8080 --out distilled_pack.json
  python3 tools/pdf2qi.py --self-test
"""

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zlib
from typing import Iterator, List, Optional, Tuple


def iter_pdf_pages(pdf_path: str, max_pages: int = 0) -> Iterator[Tuple[int, str]]:
    """Stream PDF pages one by one with minimal RAM (supports pypdf, PyMuPDF, pdftotext, or zlib fallback)."""
    # 1. Try PyMuPDF (fitz) — fastest for 5,000-page PDFs
    try:
        import fitz  # type: ignore

        doc = fitz.open(pdf_path)
        total = len(doc)
        limit = min(total, max_pages) if max_pages > 0 else total
        for idx in range(limit):
            yield idx + 1, doc[idx].get_text("text") or ""
        doc.close()
        return
    except ImportError:
        pass

    # 2. Try pypdf / PyPDF2
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(pdf_path)
            total = len(reader.pages)
            limit = min(total, max_pages) if max_pages > 0 else total
            for idx in range(limit):
                yield idx + 1, reader.pages[idx].extract_text() or ""
            return
        except ImportError:
            pass

    # 3. Try poppler pdftotext CLI (very fast on huge PDFs, splits pages by \f)
    if shutil.which("pdftotext"):
        cmd = ["pdftotext"]
        if max_pages > 0:
            cmd += ["-l", str(max_pages)]
        cmd += [pdf_path, "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdout is not None
        page_num = 1
        buf = bytearray()
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            start = 0
            while True:
                ff = chunk.find(b"\x0c", start)
                if ff < 0:
                    buf.extend(chunk[start:])
                    break
                buf.extend(chunk[start:ff])
                yield page_num, buf.decode("utf-8", errors="ignore")
                buf.clear()
                page_num += 1
                start = ff + 1
        if buf:
            yield page_num, buf.decode("utf-8", errors="ignore")
        proc.wait()
        return

    # 4. Zero-dependency basic PDF text stream extractor (works for simple uncompressed/FlateDecode PDFs)
    with open(pdf_path, "rb") as f:
        data = f.read()
    page_num = 1
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        raw = m.group(1)
        try:
            raw = zlib.decompress(raw)
        except Exception:
            pass
        tokens = re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)", raw)
        if tokens:
            text = " ".join(t.decode("latin-1", errors="ignore") for t in tokens)
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) >= 20:
                yield page_num, text
                page_num += 1
                if max_pages > 0 and page_num > max_pages:
                    return


def iter_text_sections(path: str) -> Iterator[Tuple[int, str]]:
    """Read Markdown or TXT manuals split into logical pages/chunks."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    # Split on markdown headings or double blank lines
    parts = re.split(r"(?m)(?=^#{1,3}\s+)", content)
    if len(parts) <= 1:
        parts = re.split(r"\n{3,}", content)
    for idx, part in enumerate(parts, start=1):
        txt = part.strip()
        if txt:
            yield idx, txt


HEADING_RE = re.compile(
    r"^(?:"
    r"#{1,4}\s+(?P<md>.+)|"
    r"(?P<sec>[A-Z]?\d+(?:\.\d+){1,3})\s+(?P<sectitle>[A-Za-z][A-Za-z0-9_(),/ \-]{2,80})|"
    r"(?P<mnemonic>[A-Z][A-Z0-9_]{1,12})\s*(?:\([A-Za-z0-9 ,\-]{2,40}\))?\s*[:\-–]\s*(?P<mdesc>.+)"
    r")$"
)


def clean_whitespace(s: str) -> str:
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{2,}", "\n", s)
    return s.strip()


def truncate_sentence(text: str, max_chars: int = 380) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if last_dot >= max_chars // 2:
        return cut[: last_dot + 1].strip()
    last_sp = cut.rfind(" ")
    return (cut[:last_sp] if last_sp > 0 else cut).strip() + "..."


def extract_chunks_from_page(page_num: int, text: str) -> List[Tuple[int, str, str]]:
    """Return list of (page_num, title, body) extracted from one page."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    chunks: List[Tuple[int, str, str]] = []
    cur_title: Optional[str] = None
    cur_body: List[str] = []

    def flush() -> None:
        nonlocal cur_title, cur_body
        if cur_title and cur_body:
            body = clean_whitespace(" ".join(cur_body))
            if len(body) >= 35:
                chunks.append((page_num, cur_title, body))
        cur_body = []

    for ln in lines:
        # Skip common page headers/footers like "Page 142" or copyright noise
        if re.match(r"^(?:Page|Página|ARM DDI|Copyright|\d{1,5})$", ln, re.I):
            continue
        m = HEADING_RE.match(ln)
        if m:
            flush()
            if m.group("md"):
                cur_title = m.group("md").strip()
            elif m.group("sectitle"):
                cur_title = f"{m.group('sec')} {m.group('sectitle').strip()}"
            elif m.group("mnemonic"):
                cur_title = m.group("mnemonic").strip()
                if m.group("mdesc"):
                    cur_body.append(m.group("mdesc").strip())
        else:
            if cur_title is None:
                cur_title = f"Seção Pág. {page_num}"
            cur_body.append(ln)

    flush()
    return chunks


def distill_with_local_llm(llm_url: str, title: str, body: str) -> Optional[Tuple[str, str]]:
    """Optional: ask local llama-server (Qwen/QI) to summarize a technical chunk into crisp PT-BR Q&A."""
    url = llm_url.rstrip("/") + "/v1/chat/completions"
    prompt = (
        f"Trecho técnico ({title}):\n{body[:1400]}\n\n"
        "Gere EXATAMENTE duas linhas em português técnico direto:\n"
        "PERGUNTA: <pergunta curta que um engenheiro faria sobre este assunto>\n"
        "RESPOSTA: <resposta técnica exata em até 2 frases curtas sem inventar nada fora do trecho>"
    )
    payload = json.dumps(
        {
            "model": "loyal",
            "temperature": 0.15,
            "max_tokens": 160,
            "messages": [
                {"role": "system", "content": "Você extrai fatos técnicos exatos de manuais de engenharia."},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")

    try:
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        q_m = re.search(r"PERGUNTA:\s*(.+)", content)
        a_m = re.search(r"RESPOSTA:\s*(.+)", content, re.S)
        if q_m and a_m:
            q = q_m.group(1).strip()
            a = re.sub(r"\s+", " ", a_m.group(1)).strip()
            if len(q) >= 4 and len(a) >= 12:
                return q, a
    except Exception:
        pass
    return None


def make_question_from_title(title: str, area: str) -> str:
    clean_t = re.sub(r"^[A-Z]?\d+(?:\.\d+)*\s+", "", title).strip()
    if len(clean_t) < 3:
        clean_t = title
    low = clean_t.lower()
    if any(low.startswith(p) for p in ("o que", "como ", "qual ", "quais ", "por que")):
        return clean_t
    return f"O que é {clean_t} em {area}?"


def ingest_manual(
    input_path: str,
    area: str,
    subarea: str,
    auditor: str,
    max_pages: int = 0,
    max_records: int = 5000,
    llm_url: Optional[str] = None,
) -> dict:
    ext = os.path.splitext(input_path)[1].lower()
    page_iter = iter_pdf_pages(input_path, max_pages=max_pages) if ext == ".pdf" else iter_text_sections(input_path)

    today = datetime.date.today().strftime("%Y%m%d")
    slug = re.sub(r"[^a-z0-9]+", "-", area.lower()).strip("-") or "manual"
    records = []
    seen_q = set()

    for page_num, page_text in page_iter:
        for pno, title, body in extract_chunks_from_page(page_num, page_text):
            if len(records) >= max_records:
                break
            if llm_url:
                qa = distill_with_local_llm(llm_url, title, body)
                if qa:
                    q, a = qa
                else:
                    q, a = make_question_from_title(title, area), truncate_sentence(body)
            else:
                q = make_question_from_title(title, area)
                a = truncate_sentence(body)

            q_key = q.lower().strip()
            if q_key in seen_q:
                continue
            seen_q.add(q_key)

            rec_id = f"{slug}-{today}-{len(records) + 1:05d}"
            records.append(
                {
                    "id": rec_id,
                    "estado": "certified",
                    "area": area,
                    "subarea": f"{subarea} · Pág. {pno}",
                    "pergunta": q,
                    "resposta": f"{a} (Fonte: {os.path.basename(input_path)}, pág. {pno})",
                    "auditor_declarado": auditor,
                    "commit_sha": "manual-ingest",
                }
            )
        if len(records) >= max_records:
            break

    return {
        "pack_id": f"{slug}-manual",
        "area": area,
        "subarea": subarea,
        "source_file": os.path.basename(input_path),
        "records": records,
    }


def run_self_test() -> int:
    sample_md = "/tmp/qi_pdf2qi_selftest.md"
    out_json = "/tmp/qi_pdf2qi_selftest.json"
    with open(sample_md, "w", encoding="utf-8") as f:
        f.write(
            "# ADD (shifted register)\n"
            "Adds a register value and an optionally-shifted register value, writing the result to the destination register in 1 cycle. Example: ADD X0, X1, X1, LSL #1 computes X1 * 3 without MUL.\n\n"
            "# SDOT (vector)\n"
            "Signed 8-bit integer dot product instruction introduced in ARMv8.2-A. Multiplies 4 signed bytes and accumulates into 32-bit lanes in a single NEON instruction.\n\n"
            "# LDP e STP\n"
            "Load Pair and Store Pair transfer two 64-bit registers to or from memory in one instruction. Bare-metal leaf hot functions avoid STP/LDP to the stack to guarantee zero spills.\n"
        )
    pack = ingest_manual(sample_md, area="ARM64", subarea="SelfTest", auditor="@jrqsoft")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(pack, f, ensure_ascii=False, indent=2)
    os.remove(sample_md)
    os.remove(out_json)
    assert len(pack["records"]) == 3, f"Expected 3 records, got {len(pack['records'])}"
    print(f"[PASS] pdf2qi.py self-test OK: {len(pack['records'])} registros extraidos!")
    for r in pack["records"]:
        print(f"  - Q: {r['pergunta']} -> {r['resposta'][:70]}...")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="QI Technical Manual Injector (PDF/MD/TXT -> QI JSON/.tdbl)")
    ap.add_argument("input", nargs="?", help="Path to PDF, Markdown, or TXT technical manual")
    ap.add_argument("--area", default="Engenharia", help="Knowledge area (e.g. ARM64, C11, Linux)")
    ap.add_argument("--subarea", default="Manual Técnico", help="Subarea label")
    ap.add_argument("--auditor", default="@jrqsoft", help="GitHub handle stamp")
    ap.add_argument("--out", default="qi_manual_pack.json", help="Output JSON file for QI Assistant Importar JSON")
    ap.add_argument("--max-pages", type=int, default=0, help="Limit number of PDF pages (0 = all pages)")
    ap.add_argument("--max-records", type=int, default=5000, help="Max extracted Q&A records")
    ap.add_argument("--llm-url", default=None, help="Optional local llama-server URL to distill PT-BR Q&A")
    ap.add_argument("--self-test", action="store_true", help="Run built-in ingestion self-test")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.input or not os.path.exists(args.input):
        ap.error("Informe um arquivo PDF, MD ou TXT válido (ou use --self-test).")

    pack = ingest_manual(
        input_path=args.input,
        area=args.area,
        subarea=args.subarea,
        auditor=args.auditor,
        max_pages=args.max_pages,
        max_records=args.max_records,
        llm_url=args.llm_url,
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(pack, f, ensure_ascii=False, indent=2)

    print(
        f"⚡ Manual ingerido com sucesso: {len(pack['records'])} lições gravadas em {args.out}\n"
        f"   Envie {args.out} para o celular e toque em '📥 Importar JSON' no QI Assistant!"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
