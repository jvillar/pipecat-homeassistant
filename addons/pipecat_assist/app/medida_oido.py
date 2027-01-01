"""How long a local speech recogniser takes on this machine, and the memory it needs. Runs apart, with low priority:

    python medida_oido.py <folder with wav files> <working folder>

It downloads the model to the working folder (temporary: it must not end up in the backups) and leaves `medida.json` there.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tarfile
import time
import urllib.request
import wave
from pathlib import Path

MODELO = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{MODELO}.tar.bz2"
SHA256 = "45894326b0394a80b928be7f80dad937e94275acd0ebbd8de356c95f4d539f9d"
FICHEROS = ("encoder.int8.onnx", "encoder.int8.weights", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
CUANTAS = 30


def _estado(clave: str, ruta: str = "/proc/self/status") -> int:
    try:
        return next(int(x.split()[1]) // 1024 for x in Path(ruta).read_text().splitlines() if x.startswith(clave))
    except (OSError, StopIteration):
        return 0


def _grados() -> float:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except OSError:
        return 0.0


def descarga(destino: Path) -> Path:
    carpeta = destino / MODELO
    if all((carpeta / f).is_file() for f in FICHEROS):
        return carpeta
    paquete = destino / "modelo.tar.bz2"
    urllib.request.urlretrieve(URL, paquete)
    with paquete.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            paquete.unlink()
            raise ValueError("the model is not the expected one")
    with tarfile.open(paquete) as t:
        for m in t:
            if Path(m.name).name in FICHEROS and m.isfile():
                t.extract(m, destino, filter="data")
    paquete.unlink()
    return carpeta


def mide(audios: list[Path], modelo: Path, hilos: int) -> dict:
    import numpy as np
    import sherpa_onnx

    t = time.monotonic()
    oido = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(modelo / "encoder.int8.onnx"), decoder=str(modelo / "decoder.int8.onnx"), joiner=str(modelo / "joiner.int8.onnx"),
        tokens=str(modelo / "tokens.txt"), num_threads=hilos, model_type="nemo_transducer",
    )
    carga, tiempos = time.monotonic() - t, []
    for ruta in audios:
        with wave.open(str(ruta)) as w:
            hz, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        t = time.monotonic()
        s = oido.create_stream()
        s.accept_waveform(hz, x * min(16, 0.9 / (float(abs(x).max()) + 1e-6)))
        oido.decode_stream(s)
        tiempos.append((round(len(x) / hz, 1), round(time.monotonic() - t, 2)))
    orden = sorted(y for _, y in tiempos)
    return {
        "hilos": hilos, "carga": round(carga, 1), "mediana": orden[len(orden) // 2], "p90": orden[int(0.9 * (len(orden) - 1))],
        "peor": orden[-1], "memoria_mb": _estado("VmRSS"), "grados": _grados(), "tiempos": tiempos,
    }


def main(audios: str, trabajo: str) -> None:
    os.nice(10)
    destino = Path(trabajo)
    salida = destino / "medida.json"
    r: dict = {"libre_mb": _estado("MemAvailable", "/proc/meminfo"), "grados": _grados(), "pasadas": []}
    try:
        t = time.monotonic()
        modelo = descarga(destino)
        r["descarga"] = round(time.monotonic() - t)
        rutas = sorted(Path(audios).glob("*.wav"))[-CUANTAS:]
        for hilos in (2, 3, 4):
            r["pasadas"].append(mide(rutas, modelo, hilos))
            salida.write_text(json.dumps(r))
        r["libre_despues_mb"] = _estado("MemAvailable", "/proc/meminfo")
    except Exception as err:
        r["error"] = f"{type(err).__name__}: {err}"
    r["fin"] = True
    salida.write_text(json.dumps(r))


if __name__ == "__main__":
    main(*sys.argv[1:3])
