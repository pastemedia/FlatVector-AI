"""Generate per-file installer instructions for a fully extracted distribution."""

import sys, zipfile
from pathlib import PurePosixPath

with zipfile.ZipFile(sys.argv[1]) as z:
    names = [
        PurePosixPath(n).relative_to("FlatVector")
        for n in z.namelist()
        if not n.endswith("/")
    ]
names.append(PurePosixPath("runtime/turbo/pix2pix-turbo.bin"))


def win(path):
    return str(path).replace("/", "\\").replace("$", "$$")


with open("install-files.nsh", "w") as f, open("remove-files.nsh", "w") as r:
    dirs = set()
    for path in sorted(set(names)):
        if path.name == "Install.exe":
            continue
        dirs.update(path.parents)
        parent = win(path.parent)
        filename = win(path)
        print(f'!insertmacro IncludeOfflineFile "{filename}" "{parent}"', file=f)
        print(f'Delete "$INSTDIR\\{filename}"', file=r)
    for d in sorted(dirs, reverse=True):
        if str(d) != ".":
            print(f'RMDir "$INSTDIR\\{win(d)}"', file=r)
