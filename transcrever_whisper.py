#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, pathlib
from tqdm import tqdm
from faster_whisper import WhisperModel

# --- FFmpeg portátil (usa ./ffmpeg/bin) ---
BASE = pathlib.Path(__file__).parent
FFBIN = BASE / "ffmpeg" / "bin"
os.environ["PATH"] = str(FFBIN) + os.pathsep + os.environ.get("PATH", "")

# ===== CONFIG =====
ARQUIVO = "como-integrar-seu-qlik-sense-saas-cloud-com-whatsapp.mp3"  # troque se o nome mudar
SAIDA   = "transcricao_local.txt"
IDIOMA  = "pt"          # force PT; use None para auto-detecção
MODELO  = "medium"      # opções: tiny / base / small / medium / large-v3
COMPUTE = "int8"        # int8 (CPU leve), int8_float32 (melhor), float32 (mais pesado)

def main():
    print("[INFO] Carregando modelo:", MODELO, "| compute:", COMPUTE)
    model = WhisperModel(MODELO, device="cpu", compute_type=COMPUTE)  # CPU-only (sem GPU)

    print("[INFO] Transcrevendo:", ARQUIVO)
    segments, info = model.transcribe(
        str(BASE / ARQUIVO),
        language=IDIOMA,
        vad_filter=True,   # remove silêncios/ruído
        beam_size=5,       # qualidade; reduza p/ 1-3 se quiser mais rápido
    )
    print(f"[INFO] Detecção: idioma={info.language} (p={info.language_probability:.2f})")

    with open(BASE / SAIDA, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg.text.strip() + "\n")

    print("[OK] Transcrição salva em:", SAIDA)

if __name__ == "__main__":
    main()
