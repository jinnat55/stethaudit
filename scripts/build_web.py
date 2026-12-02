"""Inline results into web/index.html so the dashboard is one file that opens anywhere (no install, no server)."""
import json, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
data = (root / "web" / "data.json").read_text()
src = (root / "web" / "index.src.html").read_text()
(root / "web" / "index.html").write_text(src.replace("/*DATA*/", data.replace("</", "<\\/")))
print("built web/index.html", len(src) + len(data), "bytes")
