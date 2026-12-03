"""Inline results into web/index.html so the dashboard is one file that opens anywhere (no install, no server)."""
import json, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
rd = lambda p: p.read_text().replace("</", "<\\/")
src = (root / "web" / "index.src.html").read_text()
out = (src.replace("/*DATA*/", rd(root / "web" / "data.json"))
          .replace("/*SCENE*/", rd(root / "web" / "scene.json"))
          .replace("/*LINKS*/", rd(root / "stethaudit" / "circor_links.json")))
(root / "web" / "index.html").write_text(out)
print("built web/index.html", len(out), "bytes")
