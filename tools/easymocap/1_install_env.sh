#!/usr/bin/env bash
# EasyMocap env (.venv-easymocap): its own small packages first, then the main .venv's packages
# (torch 2.15 + CUDA, numpy, opencv...) through a .pth file, so no 3 GB re-download and
# nothing installed here can change .venv.
set -e
cd ~/multiview4D
UV=/home/youss/.local/bin/uv
pkill -f "uv pip install.*venv-easymocap" 2>/dev/null || true
rm -rf .venv-easymocap
"$UV" venv -q --python 3.12 .venv-easymocap
PY=$PWD/.venv-easymocap/bin/python
OWN=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
MAIN=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
# a .pth line is appended to sys.path, AFTER this env's own site-packages
echo "$MAIN" > "$OWN/zz_main_venv.pth"
"$PY" -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__)"
echo "== EasyMocap's extra packages (none of them pull torch or numpy: --no-deps)"
MISSING=$("$PY" - <<'EOF'
import importlib.util as u
need = {"ipdb": "ipdb", "joblib": "joblib", "tqdm": "tqdm", "yacs": "yacs", "tabulate": "tabulate",
        "termcolor": "termcolor", "func_timeout": "func_timeout", "chumpy": "chumpy", "smplx": "smplx",
        "pyrender": "pyrender", "trimesh": "trimesh", "yaml": "PyYAML", "cv2": "opencv-python",
        "scipy": "scipy", "tensorboard": "tensorboard", "gdown": "gdown", "pycocotools": "pycocotools",
        "freetype": "freetype-py", "pyglet": "pyglet", "OpenGL": "PyOpenGL", "imageio": "imageio",
        "networkx": "networkx", "IPython": "ipython", "six": "six", "decorator": "decorator"}
print(" ".join(p for m, p in need.items() if u.find_spec(m) is None))
EOF
)
echo "installing: $MISSING"
UV_HTTP_TIMEOUT=900 "$UV" pip install -q --python "$PY" pip "setuptools<81" wheel
# chumpy's setup.py imports pip and is not declared: build it without isolation
if echo " $MISSING " | grep -q " chumpy "; then
  UV_HTTP_TIMEOUT=900 "$UV" pip install -q --python "$PY" --no-deps --no-build-isolation chumpy
  MISSING=$(echo " $MISSING " | sed 's/ chumpy / /')
fi
[ -z "${MISSING// }" ] || UV_HTTP_TIMEOUT=900 "$UV" pip install -q --python "$PY" --no-deps $MISSING
# ipython (for ipdb) needs a few small helpers
UV_HTTP_TIMEOUT=900 "$UV" pip install -q --python "$PY" --no-deps \
    traitlets jedi parso pexpect ptyprocess prompt_toolkit wcwidth pygments matplotlib-inline stack_data \
    executing asttokens pure_eval 2>/dev/null || true
echo "== EasyMocap itself (editable, no dependency resolution)"
"$UV" pip install -q --python "$PY" --no-deps --no-build-isolation -e third_party/EasyMocap
echo "== import check"
"$PY" - <<'EOF'
import torch, numpy, cv2
print("torch", torch.__version__, "numpy", numpy.__version__, "opencv", cv2.__version__, "gpu", torch.cuda.get_device_name(0))
for m in ["easymocap", "chumpy", "smplx", "pyrender", "yacs", "easymocap.estimator.yolohrnet_wrapper",
          "easymocap.smplmodel", "easymocap.pipeline"]:
    try:
        __import__(m); print("ok  ", m)
    except Exception as e:
        print("FAIL", m, "->", type(e).__name__, str(e)[:200])
EOF
