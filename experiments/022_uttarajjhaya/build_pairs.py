"""
Experiment 022: verse-aligned Ardhamagadhi-English pairs from the Uttarajjhaya (Uttaradhyayana).

Prakrit : the romanised Uttarajjhaya in data/archive/prakritnlp_text_corpus.json
          (prakrit_texts edition; every verse ends with "// Utt.<running number>").
English : Hermann Jacobi, Jaina Sutras Part II (Sacred Books of the East 45, 1895; public
          domain), one downloaded page per lecture (sbe4503.htm = lecture 1 ... sbe4538.htm = 36).
          Jacobi closes every verse with its number in brackets: "... Listen to me. (1)".

Alignment is by lecture and verse number. A lecture is used only when the two sources agree on
the number of verses, so a shifted numbering cannot produce wrong pairs silently.

Usage (from project root):
  python experiments/022_uttarajjhaya/build_pairs.py <folder with the downloaded sbe45NN.htm pages>
Writes data/uttarajjhaya/pairs.tsv and prints a per-lecture table.
"""
import csv
import html
import json
import os
import re
import sys

sys.path.insert(0, "src")
from translit import to_devanagari  # noqa: E402

OUT = "data/uttarajjhaya/pairs.tsv"
# A verse number in brackets. The scanned source misreads digits: (to) for (10), (is) for (15),
# (4!) for (41), (i 29) for (129), and sometimes loses the opening bracket: 08) for (18).
MARK = re.compile(r"\(([0-9IlOoStzZis!][0-9IlOoStzZis! ,\-]{0,7})\)|(?<![\w(])([0-9IlOo]{2,3})\)")
OCR = str.maketrans({"I": "1", "l": "1", "t": "1", "i": "1", "!": "1", "O": "0", "o": "0", "S": "5", "s": "5",
                     "z": "2", "Z": "2"})


def prakrit_chapters():
    texts = json.load(open("data/archive/prakritnlp_text_corpus.json", encoding="utf-8"))["texts"]
    content = [t for t in texts if t["text_name"].startswith("Agam_43")][0]["content"]
    chapters, cur, buf = [], None, []
    for line in content.split("\n"):
        line = line.strip()
        head = re.fullmatch(r"\[([^\]]{3,40})\]", line)
        if head:
            cur = {"title": head.group(1), "verses": []}
            chapters.append(cur)
            buf = []
            continue
        if cur is None or not line:
            buf = [] if not line else buf
            continue
        m = re.search(r"//\s*Utt\.(\d+)", line)
        if m:
            buf.append(line[:m.start()])
            text = " ".join(x.strip() for x in buf if x.strip())
            cur["verses"].append(re.sub(r"\s*\|\s*", " । ", text).strip())
            buf = []
        elif not line.startswith("["):
            buf.append(line)
    return chapters


def lecture_text(path):
    """Plain text of the lecture from the page body: verses in reading order, footnotes removed."""
    s = open(path, encoding="utf-8", errors="replace").read()
    start = s.find('data-slot="reader-prose"')
    if start < 0:
        return ""
    body = s[start:]
    for stop in ('id="fn-', "data-footnotes", "</article>"):   # the footnote section follows the text
        cut = body.find(stop)
        if cut > 0:
            body = body[:cut]
    body = re.sub(r"<a></a>", "", body)
    body = re.sub(r'<a href="#fn-[^"]*"[^>]*>[^<]*</a>', "", body)        # footnote references
    body = re.sub(r"<p>\s*<a>p\. \d+</a>\s*</p>", " ", body)              # page markers
    body = re.sub(r"</?(?:i|b|em|strong|font|span|sup|sub)(?:\s[^>]*)?>", "", body)   # inline tags: no space
    body = re.sub(r"<[^>]+>", " ", body)
    text = re.sub(r"\s+", " ", html.unescape(body)).strip()
    return re.sub(r"Footnotes \d+ notes.*$", "", text)


def numbers(token):
    """Verse numbers of one bracket token, after undoing digit misreadings; [] when it is not a number."""
    t = token.translate(OCR)
    if not re.fullmatch(r"[\d ,\-]+", t):
        return []
    parts = [p.replace(" ", "") for p in re.split(r"[,\-]", t)]
    if not all(p.isdigit() for p in parts if p) or not any(parts):
        return []
    nums = [int(p) for p in parts if p]
    if "-" in t and len(nums) == 2 and nums[0] < nums[1]:
        nums = list(range(nums[0], nums[1] + 1))
    return nums


def lecture_verses(text):
    """-> [(verse numbers, english)] for the run of markers that counts 1, 2, 3, ...
    A marker that does not read as the expected number is still accepted when the marker after
    it reads as the next number: that is a misread digit, not a different verse."""
    cands = []
    for m in MARK.finditer(text):
        bare = m.group(2) is not None            # "08)": the opening bracket was lost in the scan
        nums = numbers(m.group(2) if bare else m.group(1))
        if nums:
            cands.append((m.start(), m.end(), nums, bare))
    out, expect, last = [], 1, 0
    for i, (a, b, nums, bare) in enumerate(cands):
        nxt = cands[i + 1][2] if i + 1 < len(cands) else None
        if nums[0] == expect and not bare:
            pass
        elif nxt and nxt[0] == expect + 1 and len(nums) == 1:
            nums = [expect]                      # the next marker confirms the count
        else:
            continue
        out.append((nums, text[last:a]))
        last, expect = b, nums[-1] + 1
    return out, expect - 1


def clean_english(t):
    t = re.sub(r"^.*?LECTURE\.\s+[^a-z]+?\.\s+", "", t)       # page chrome and lecture heading before verse 1
    t = re.sub(r"\[paragraph continues\]", " ", t)
    t = re.sub(r"\bp\. \d+\b", " ", t)                        # page markers left in running text
    t = re.sub(r"(?<![\w(])\d{1,2}(?=[A-Z'])", "", t)          # footnote number glued to the next word
    t = re.sub(r"^\s*(?:(?:[IVX]{1,4}|\d{1,3})\.\s+)?", "", t)  # section numerals: "II. And though", "11. In the"
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pages = sys.argv[1]
    chapters = prakrit_chapters()
    rows, table = [], []
    for i, ch in enumerate(chapters, start=1):
        seq, n_en = lecture_verses(lecture_text(os.path.join(pages, f"sbe45{i + 2:02d}.htm")))
        n_pr = len(ch["verses"])
        ok = n_en == n_pr and n_pr >= 5
        table.append((i, ch["title"], n_pr, n_en, "used" if ok else "skipped"))
        if not ok:
            continue
        for nums, eng in seq:
            eng = clean_english(eng)
            pr = " ".join(ch["verses"][n - 1] for n in nums)
            # Jacobi abbreviates repeated verses and refrains: "Nami answered (see verse 8):",
            # "'Well, Gautama, &c. (as in verse 28).", "will not stand, &c.". The Prakrit repeats
            # them in full, so such a row is not a complete translation pair.
            if len(eng.split()) < 3 or not pr or re.search(r"\((?:see|as in) verse|&c\.", eng):
                continue
            rows.append([f"utt_{i:02d}_{nums[0]:03d}", to_devanagari(pr), eng, i, "+".join(map(str, nums)), pr])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "prakrit", "english", "lecture", "verses", "prakrit_roman"])
        w.writerows(rows)
    print("lecture  title                      prakrit  jacobi  status")
    for i, title, n_pr, n_en, st in table:
        print(f"{i:7d}  {title:26s} {n_pr:7d} {n_en:7d}  {st}")
    used = [t for t in table if t[4] == "used"]
    print(f"lectures used: {len(used)} of {len(table)}; pairs written: {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
