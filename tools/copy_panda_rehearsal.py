"""Put the tested end-of-placement routine in a copy of the single-file Panda runner."""
import ast
from pathlib import Path
import sys


def copy_runner(source, out):
    text = source.read_text()
    tree = ast.parse(text)
    functions = {f.name:f for f in tree.body if isinstance(f, ast.FunctionDef)}
    start = functions["place"]
    lines = text.splitlines(keepends=True)
    old = ''.join(lines[start.lineno-1:start.end_lineno])
    checked = Path(__file__).resolve().parents[1]/'src/custom/mission_5/placement.py'
    code = checked.read_text()
    fn = {f.name:f for f in ast.parse(code).body if isinstance(f, ast.FunctionDef)}
    if ("Stopped at placement limit" not in old or "world_command" not in old
            or "def finish_grip(" in text or "MOTION_SECONDS = 120.0" not in text):
        raise ValueError("Unexpected working copy. Left original untouched.")
    marker = '    node.log("[place] Stopped at placement limit")'
    if old.count(marker) != 1 or old.count('range(240)') != 1:
        raise ValueError("Unexpected placement loop")
    helper = ast.get_source_segment(code, fn['finish_grip'])
    suffix = code[code.index('    reason = "time limit"'):]
    new = old.replace(marker,suffix).replace('range(240)', 'range(600)')
    new = new.replace('if opened >= 32:\n                return',
                      'if opened >= 32:\n                if gap <= 0.055:\n                    finish_grip(node, sensors, pub, msg, last)\n                return')
    result = text.replace(old, helper+'\n\n\n'+new).replace('MOTION_SECONDS = 120.0','MOTION_SECONDS = 300.0')
    compile(result,str(out),'exec')
    with out.open('x') as f:
        f.write(result)


if __name__ == '__main__':
    copy_runner(Path(sys.argv[1]),Path(sys.argv[2]))
