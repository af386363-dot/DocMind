
"""Per-caption table extractor + inspector. Usage:
   python table_extract.py "paper.pdf" 5 [--gap 8]
"""

import re
import sys
from collections import Counter

import fitz

CAP_RE = re.compile(r"^\s*TABLE\s+([IVXLC]+|\d+)\b", re.I)


def _group_lines(words, tol=3.0):
    words = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines, cur, cy = [], [], None

    for w in words:
        y = (w[1] + w[3]) / 2

        if cy is None or abs(y - cy) <= tol:
            cur.append(w)
            cy = y if cy is None else cy
        else:
            lines.append(sorted(cur, key=lambda a: a[0]))
            cur, cy = [w], y

    if cur:
        lines.append(sorted(cur, key=lambda a: a[0]))

    return lines


def _cells(line, gap):
    cells, cur = [], [line[0]]

    for w in line[1:]:
        if w[0] - cur[-1][2] > gap:
            cells.append(cur)
            cur = [w]
        else:
            cur.append(w)

    cells.append(cur)

    return [" ".join(x[4] for x in c) for c in cells]


def extract_tables(page, gap=8.0):
    W = page.rect.width
    mid = W / 2
    words = page.get_text("words")
    results = []

    for b in page.get_text("blocks"):
        text = b[4].strip()

        if b[6] != 0 or len(text) > 200 or not CAP_RE.match(text):
            continue

        x0, y0, x1, y1 = b[:4]

        if x1 <= mid + 5:
            cx0, cx1 = 0, mid + 2
        elif x0 >= mid - 5:
            cx0, cx1 = mid - 2, W
        else:
            cx0, cx1 = 0, W

        sel = [
            w for w in words
            if cx0 <= (w[0] + w[2]) / 2 <= cx1
            and w[1] >= y1 - 1
        ]

        rows, skipped, prev_bottom, reason = [], 0, None, None

        for line in _group_lines(sel):
            cells = _cells(line, gap)
            top = min(w[1] for w in line)
            bottom = max(w[3] for w in line)

            if not rows:
                if len(cells) >= 2:
                    rows.append(cells)
                    prev_bottom = bottom
                else:
                    skipped += 1

                    if skipped > 4:
                        reason = "no multi-column row found under caption"
                        break

                continue

            if len(cells) < 2 or top - prev_bottom > 12:
                break

            rows.append(cells)
            prev_bottom = bottom

        ok = True

        if reason is None:
            counts = Counter(len(r) for r in rows)
            modal = counts.most_common(1)[0][0] if rows else 0

            if modal < 2 or len(rows) < 2:
                ok, reason = False, "too few rows/columns"

            elif len(counts) > 1:
                ok = False
                reason = (
                    f"inconsistent cell counts per row: {dict(counts)}"
                )
        else:
            ok = False

        results.append({
            "caption": " ".join(text.split()),
            "ok": ok,
            "reason": reason,
            "rows": rows,
            "region": (
                round(cx0),
                round(y1),
                round(cx1)
            ),
            "bbox": (
                round(cx0),
                round(y1),
                round(cx1),
                round(prev_bottom if prev_bottom is not None else y1)
            )
        })

    return results


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(
            'usage: python table_extract.py "paper.pdf" PAGE [--gap 8]'
        )

    gap = (
        float(sys.argv[sys.argv.index("--gap") + 1])
        if "--gap" in sys.argv
        else 8.0
    )

    doc = fitz.open(sys.argv[1])
    page = doc[int(sys.argv[2]) - 1]

    found = extract_tables(page, gap)

    print(
        f"page {sys.argv[2]}: {len(found)} caption(s) found, gap={gap}"
    )

    for t in found:
        print(
            "\n==",
            t["caption"],
            "| region x0,y0,x1 =",
            t["region"],
            "| bbox =",
            t["bbox"]
        )

        print(
            "   STATUS:",
            "OK" if t["ok"] else f"REJECTED ({t['reason']})"
        )

        for r in t["rows"]:
            print("   ", r)
