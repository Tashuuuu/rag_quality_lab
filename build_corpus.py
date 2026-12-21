"""Write 24 Python standard-library module docs to data/docs/."""
import importlib
import pathlib

MODULES = """argparse heapq bisect textwrap difflib shlex pickle csv logging
subprocess threading tempfile shutil random statistics secrets hashlib hmac
zipfile configparser getpass glob fnmatch timeit""".split()

out = pathlib.Path("data/docs")
out.mkdir(parents=True, exist_ok=True)
for name in MODULES:
    doc = importlib.import_module(name).__doc__
    (out / f"{name}.txt").write_text(doc.strip() + "\n", encoding="utf-8")
print(f"wrote {len(MODULES)} documents")
