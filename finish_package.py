import sys, zipfile
from pathlib import Path
from pix2pix import verify, PACK, WEIGHTS, DIGEST, GRAPH


def finish(out):
    verify(PACK / WEIGHTS, DIGEST)
    verify(PACK / "pix2pix-turbo.xml", GRAPH)
    with zipfile.ZipFile(out, "a") as z:
        z.write("Install.exe", "FlatVector/Install.exe")
        z.write(
            PACK / WEIGHTS,
            "FlatVector/runtime/turbo/" + WEIGHTS,
            compress_type=zipfile.ZIP_STORED,
        )


if __name__ == "__main__":
    finish(Path(sys.argv[1]))
