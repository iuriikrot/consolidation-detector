"""Build the standalone project report using only the Python standard library."""
import base64
import html
import posixpath
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/iuriikrot/consolidation-detector/blob/main/"


def link_target(target):
    if target.startswith(("https://", "http://", "#", "mailto:")):
        return target
    return REPO + posixpath.normpath("docs/" + target)


def inline(text):
    tokens = []

    def protect(match):
        token = match.group()
        if token.startswith("`"):
            rendered = "<code>" + html.escape(token[1:-1]) + "</code>"
        else:
            image = token.startswith("!")
            found = re.fullmatch(r"!?\[([^\]]*)\]\(([^)]+)\)", token)
            label, target = found.groups()
            if image:
                path = HERE / target
                mime = "image/svg+xml" if path.suffix == ".svg" else "image/png"
                encoded = base64.b64encode(path.read_bytes()).decode()
                rendered = (f'<img src="data:{mime};base64,{encoded}" '
                            f'alt="{html.escape(label, quote=True)}" loading="lazy"/>')
            else:
                attributes = '' if target.startswith('#') else ' target="_blank" rel="noopener noreferrer"'
                rendered = (f'<a href="{html.escape(link_target(target), quote=True)}">'
                            f'{html.escape(label)}</a>')
                rendered = rendered.replace('<a href=', '<a' + attributes + ' href=', 1)
        tokens.append(rendered)
        return f"\x00{len(tokens) - 1}\x00"

    text = re.sub(r"`[^`]+`|!?\[[^\]]*\]\([^)]+\)", protect, text)
    text = html.escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    for index, token in enumerate(tokens):
        text = text.replace(f"\x00{index}\x00", token)
    return text


def main():
    lines = (HERE / "guide.md").read_text(encoding="utf-8").splitlines()
    out, toc = [], []
    index = 0
    heading_no = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        if line.startswith("```"):
            language = line[3:].strip()
            code = []
            index += 1
            while index < len(lines) and not lines[index].startswith("```"):
                code.append(lines[index])
                index += 1
            out.append(f'<pre><code class="language-{html.escape(language)}">'
                       + html.escape("\n".join(code)) + "</code></pre>")
            index += 1
            continue
        heading = re.match(r"^(#{1,6}) (.*)$", line)
        if heading:
            level, title = len(heading[1]), heading[2]
            heading_no += 1
            anchor = f"section-{heading_no}"
            out.append(f'<h{level} id="{anchor}">{inline(title)}</h{level}>')
            if level == 2:
                toc.append((anchor, title))
            index += 1
            continue
        if line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                rows.append([cell.strip() for cell in lines[index].strip().strip("|").split("|")])
                index += 1
            head = "<thead><tr>" + "".join("<th>" + inline(cell) + "</th>" for cell in rows[0]) + "</tr></thead>"
            body = "<tbody>" + "".join("<tr>" + "".join("<td>" + inline(cell) + "</td>" for cell in row) + "</tr>" for row in rows[2:]) + "</tbody>"
            out.append('<div class="table-scroll"><table>' + head + body + "</table></div>")
            continue
        if re.match(r"^(\d+\. |[-*] )", line):
            ordered = bool(re.match(r"^\d+\. ", line))
            tag = "ol" if ordered else "ul"
            items = []
            while index < len(lines) and re.match(r"^(\d+\. |[-*] )", lines[index]):
                items.append("<li>" + inline(re.sub(r"^(\d+\. |[-*] )", "", lines[index])) + "</li>")
                index += 1
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue
        paragraph = [line]
        index += 1
        while index < len(lines) and lines[index].strip():
            if lines[index].startswith(("#", "```", "|")) or re.match(r"^(\d+\. |[-*] )", lines[index]):
                break
            paragraph.append(lines[index])
            index += 1
        out.append("<p>" + inline(" ".join(paragraph)) + "</p>")
    navigation = "".join(f'<a href="#{anchor}">{html.escape(title)}</a>' for anchor, title in toc)
    style = '''
:root{font:17px/1.68 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#17243a;background:#f3f6fb;--muted:#53657e;--blue:#2563eb}
*{box-sizing:border-box}body{margin:0}a{color:#1d4ed8;text-decoration-thickness:1px;text-underline-offset:3px}a:hover{color:#0f766e}
header{background:#142640;color:white;padding:30px max(24px,calc((100vw - 1500px)/2));border-bottom:5px solid #38bdf8}header .brand{font-size:25px;font-weight:750;letter-spacing:-.6px}header .tag{display:inline-block;margin-left:12px;padding:2px 12px;border:1px solid #8baccb;border-radius:30px;font-size:14px}header p{max-width:950px;margin:6px 0 10px;color:#cbd9ea}header a{color:#b6dcff}
.layout{display:grid;grid-template-columns:260px minmax(0,1140px);gap:30px;max-width:1500px;margin:30px auto;padding:0 24px}nav{position:sticky;top:22px;align-self:start;max-height:calc(100vh - 45px);overflow:auto;font-size:14px;line-height:1.45;padding:16px;background:white;border-radius:12px;border:1px solid #dde5ef}nav strong{display:block;color:#53657e;margin-bottom:10px}nav a{display:block;padding:8px 4px;text-decoration:none;border-bottom:1px solid #edf2f7}main{min-width:0;background:white;padding:35px 42px;border:1px solid #dde5ef;border-radius:14px;box-shadow:0 8px 30px #0f172a05}
h1{font-size:35px;line-height:1.2;letter-spacing:-1px;margin:0 0 24px}h2{font-size:27px;line-height:1.3;border-top:1px solid #dce5ef;padding-top:30px;margin:44px 0 18px;scroll-margin-top:20px}h3{font-size:21px;line-height:1.35;margin:30px 0 12px}p{margin:12px 0 18px}strong{font-weight:700}code{font: .86em/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;background:#eef3f9;color:#1e3a5f;border-radius:4px;padding:2px 5px;overflow-wrap:anywhere}pre{padding:18px 20px;background:#10243c;border-radius:9px;color:#e2edfa;overflow:auto;font-size:15px;line-height:1.5}pre code{background:none;color:inherit;padding:0;overflow-wrap:normal;font-size:inherit}img{display:block;max-width:100%;height:auto;margin:22px auto;border:1px solid #e2e8f0;border-radius:9px}li{padding-left:4px;margin:8px 0}.table-scroll{overflow-x:auto;border:1px solid #dbe4ef;border-radius:9px;margin:20px 0 25px}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.55}th,td{text-align:left;vertical-align:top;padding:11px 13px;border-bottom:1px solid #e2e8f0;min-width:110px;overflow-wrap:anywhere}th{font-weight:700;background:#edf3fa;color:#153051}tbody tr:nth-child(even){background:#f8fafc}tbody tr:last-child td{border-bottom:0}footer{max-width:1460px;padding:0 24px 35px;margin:auto;color:var(--muted);font-size:14px}::selection{background:#bfdbfe}
@media(max-width:1050px){.layout{grid-template-columns:1fr;max-width:950px}nav{position:static;max-height:none;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 18px}nav strong{grid-column:1/-1}main{padding:30px}}@media(max-width:600px){:root{font-size:16px}.layout{padding:0 10px;gap:16px;margin:16px auto}header{padding:22px 18px}.brand{font-size:22px!important}main{padding:23px 17px;border-radius:8px}h1{font-size:29px}h2{font-size:24px}nav{display:block;font-size:13px}pre{padding:14px;font-size:14px}th,td{padding:9px;font-size:12px;min-width:115px}}
@media print{header,nav,footer{display:none}.layout{display:block;margin:0;padding:0;max-width:none}main{padding:0;border:0;box-shadow:none}h2{break-after:avoid}img,pre,tr{break-inside:avoid}a{color:inherit;text-decoration:none}.table-scroll{overflow:visible}pre{white-space:pre-wrap;background:#f1f5f9;color:#17243a}}
'''
    content = ('<!doctype html><html lang="ru"><head><meta charset="utf-8"/>'
               '<meta name="viewport" content="width=device-width, initial-scale=1"/>'
               '<meta name="color-scheme" content="light"/>'
               '<title>Consolidation Detector · описание учебного проекта</title><style>' + style + '</style></head><body>'
               '<header><div class="brand">Consolidation Detector</div>'
               '<p>Учебный проект: постановка задачи, данные, методы расчёта и воспроизводимые результаты.</p>'
               '<a href="https://github.com/iuriikrot/consolidation-detector" target="_blank" rel="noopener noreferrer">Код и примеры на GitHub</a>'
               ' · <a href="https://github.com/tg12/cdf" target="_blank" rel="noopener noreferrer">Исходный CDF: tg12/cdf</a></header>'
               '<div class="layout"><nav aria-label="Оглавление"><strong>Содержание</strong>' + navigation + '</nav><main>'
               + '\n'.join(out) + '</main></div><footer>Автономный файл: все иллюстрации встроены. '
               'Расчётный профиль: 12.0.0. Учебные схемы и реальные рыночные примеры подписаны отдельно.'
               '</footer></body></html>')
    (HERE / "guide.html").write_text(content, encoding="utf-8", newline="\n")
    print("Built docs/guide.html (" + str(len(content.encode())) + " bytes)")


if __name__ == "__main__":
    main()
