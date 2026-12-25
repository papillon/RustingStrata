#!/usr/bin/env python3
"""Build the haystack for run.py: English text from local /usr/share/doc files, interleaved in 12,000-character
excerpts so that every depth mixes manuals, FAQs and changelogs.

    tools/qwen4_kv_cache/corpus.py OUT.txt [CHARS]

CHARS defaults to 640000 (158,921 Qwen4 tokens on the machine of docs/qwen4-kv-cache-results.md). The text depends
on the documentation the machine has installed: another machine builds another haystack.
"""
import sys
from pathlib import Path

FIRST = ['/usr/share/doc/cryptsetup/FAQ.md', '/usr/share/doc/man-db/man-db-manual.txt', '/usr/share/doc/pcre2/pcre2.txt',
         '/usr/share/doc/Linux-PAM/Linux-PAM_SAG.txt', '/usr/share/doc/libjpeg-turbo/libjpeg.txt',
         '/usr/share/doc/GraphicsMagick/NEWS.txt', '/usr/share/doc/openvpn/management-notes.txt']

out = Path(sys.argv[1])
target = int(sys.argv[2]) if len(sys.argv) > 2 else 640_000
first = [p for p in FIRST if Path(p).is_file()]
extra = sorted(str(p) for p in Path('/usr/share/doc').rglob('*') if p.is_file() and p.suffix in ('.txt', '.md')
               and 40_000 < p.stat().st_size < 2_000_000 and str(p) not in FIRST)
srcs = first + extra[:20 - len(first)]
docs = [Path(p).read_text(errors='replace') for p in srcs]
parts = []
for off in range(0, max(map(len, docs)), 12_000):
    for p, d in zip(srcs, docs):
        if off < len(d):
            parts.append(f'[REFERENCE DOCUMENT: {Path(p).name}, excerpt {off // 12_000}]\n' + d[off:off + 12_000])
text = '\n\n'.join(parts)[:target]
if len(text) < target:
    sys.exit(f'only {len(text)} of {target} characters in {len(srcs)} files')
out.write_text(text)
print(f'{len(text)} characters from {len(srcs)} files -> {out}')
