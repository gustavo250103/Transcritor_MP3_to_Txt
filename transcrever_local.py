#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, pathlib, traceback
from faster_whisper import WhisperModel

# --- FFmpeg portátil (usa ./ffmpeg/bin) ---
BASE = pathlib.Path(__file__).parent
FFBIN = BASE / "ffmpeg" / "bin"
os.environ["PATH"] = str(FFBIN) + os.pathsep + os.environ.get("PATH", "")

ARQUIVO = "the-only-docker-tutorial-you-need-to-get-started.mp3"  # ajuste se necessário
SAIDA   = "transcricao_local.txt"
IDIOMA  = "en"
MODELO  = "small"      # tiny/base/small/medium/large-v3
COMPUTE = "int8"        # int8 / int8_float32 / float32

def main():
    try:
        print("[DEBUG] Python:", os.sys.executable)
        print("[DEBUG] CWD   :", os.getcwd())
        print("[DEBUG] FFmpeg:", (FFBIN / "ffmpeg.exe").exists(), "|", FFBIN / "ffmpeg.exe")
        print("[DEBUG] FFprobe:", (FFBIN / "ffprobe.exe").exists(), "|", FFBIN / "ffprobe.exe")
        print("[DEBUG] Arquivo existe?:", (BASE / ARQUIVO).exists(), "|", BASE / ARQUIVO)

        if not (BASE / ARQUIVO).exists():
            raise FileNotFoundError(f"Arquivo de áudio não encontrado: {BASE/ARQUIVO}")

        print("[INFO] Carregando modelo:", MODELO, "| compute:", COMPUTE)
        model = WhisperModel(MODELO, device="cpu", compute_type=COMPUTE)  # CPU-only

        print("[INFO] Transcrevendo:", ARQUIVO)
        segments, info = model.transcribe(
            str(BASE / ARQUIVO),
            language=IDIOMA,
            vad_filter=True,
            beam_size=1,
        )
        print(f"[INFO] Detecção: idioma={info.language} (p={info.language_probability:.2f})")

        with open(BASE / SAIDA, "w", encoding="utf-8") as f:
            for seg in segments:
                f.write(seg.text.strip() + "\n")

        print("[OK] Transcrição salva em:", SAIDA)
    except Exception as e:
        print("[FATAL] Erro ao transcrever:")
        print(e)
        traceback.print_exc()

if __name__ == "__main__":
    main()
