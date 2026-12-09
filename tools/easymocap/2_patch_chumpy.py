"""Patch the chumpy copy installed in .venv-easymocap for Python 3.12 + NumPy 2 (chumpy 0.70 is unmaintained).
- inspect.getargspec was removed in Python 3.11 -> getfullargspec
- `from numpy import bool, int, float, complex, object, unicode, str, nan, inf` -> builtins + numpy nan/inf
"""
import pathlib, re, sys, sysconfig

root = pathlib.Path(sysconfig.get_paths()["purelib"]) / "chumpy"
changed = []
for f in root.glob("*.py"):
    s = f.read_text()
    t = s.replace("inspect.getargspec(", "inspect.getfullargspec(")
    t = re.sub(r"^from numpy import bool, int, float, complex, object, unicode, (?:str, )?nan, inf$",
               "from numpy import nan, inf", t, flags=re.M)
    if t != s:
        f.write_text(t)
        changed.append(f.name)
print("patched:", changed or "nothing (already patched)")
import chumpy  # noqa: E402
print("chumpy ok", chumpy.__file__)
