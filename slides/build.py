"""Build index.html from src.html: inline fonts, brand images and SVG icons so the deck opens offline."""
import base64, pathlib, re
H = pathlib.Path(__file__).parent
ICONS = H / "icons"
b64 = lambda p: base64.b64encode(pathlib.Path(p).read_bytes()).decode()
html = (H / "src.html").read_text()
html = html.replace("{{DMSANS}}", b64(H / "dmsans.woff2")).replace("{{DMMONO}}", b64(H / "dmmono.ttf"))
html = html.replace("{{LOGO}}", (H / "databricks-logo.b64").read_text().strip()).replace("{{ICON}}", (H / "databricks-icon.b64").read_text().strip())
html = re.sub(r"\{\{svg:(\w+)\}\}", lambda m: "data:image/svg+xml;base64," + b64(ICONS / f"{m[1]}.svg"), html)
assert "{{" not in html, re.findall(r"\{\{[^}]*\}\}", html)
(H / "index.html").write_text(html)
print("index.html", len(html) // 1024, "KB")
