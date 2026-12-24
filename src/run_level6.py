"""Runs the Level 6 cells of the notebook on GitHub inside an already prepared Colab session
(sections 1 to 4b run, master / G / eg / r2raw in memory). LEVEL6_FROM picks the first cell to run."""
import json, urllib.request, importlib
_REF = globals().get("LEVEL6_REF", "rsc-revision-dec-2026")
_URL = f"https://raw.githubusercontent.com/Harismushtaq12/gnome-critical-materials-audit/{_REF}/critical_element_audit.ipynb"
_cells = json.loads(urllib.request.urlopen(_URL).read())["cells"]
_src = ["".join(c["source"]) for c in _cells]
_a0 = [i for i, s in enumerate(_src) if s.startswith("# Level 6")][0]
_a = [i for i, s in enumerate(_src) if s.startswith(globals().get("LEVEL6_FROM", "# Level 6"))][0]
_b = [i for i, s in enumerate(_src) if s.startswith(globals().get("LEVEL6_TO", "## 23. Headline"))][0]
_b0 = [i for i, s in enumerate(_src) if s.startswith("## 23. Headline")][0]
for _s in _src[_a0:_b0]:                       # always write the latest module files first
    if _s.startswith("%%writefile crm_rev"):
        _fn, _body = _s.split("\n", 1)
        open(_fn.split()[1], "w").write(_body)
        print("wrote", _fn.split()[1])
import crm_rev as rv, crm_rev2 as rv2
importlib.reload(rv); importlib.reload(rv2)
for _c, _s in zip(_cells[_a:_b], _src[_a:_b]):
    if _c["cell_type"] != "code" or _s.startswith("%%writefile"):
        continue
    _s = _s.replace("files.download(zipname)", "pass")
    print("\n=== RUNNING:", _s.strip().split("\n")[0][:90], flush=True)
    exec(_s, globals())
print("\n=== LEVEL 6 FINISHED")
