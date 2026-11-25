#!/usr/bin/env bash
# Uma linha por minuto com memoria, carga e GPU. Se a maquina travar, a ultima linha mostra como ela estava.
cd "$(dirname "$0")/.." || exit 1
LOG=${TCC_EXPERIMENTOS:-experimentos}/pipeline/avaliacao/saude.log
while pgrep -f '[r]etomar_tudo|[e]ncadear_v2' >/dev/null; do
    { printf '%s ' "$(date '+%d/%m %H:%M:%S')"
      free -m | awk '/Mem:/{printf "ram_disp=%sMB ",$7} /Swap:/{printf "swap_usado=%sMB ",$3}'
      printf 'carga=%s ' "$(cut -d' ' -f1 /proc/loadavg)"
      nvidia-smi --query-gpu=memory.used,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader,nounits | awk -F', ' '{printf "vram=%sMB gpu_temp=%sC gpu_uso=%s%% gpu_w=%s\n",$1,$2,$3,$4}'
    } >> "$LOG"
    sync "$LOG"
    sleep 60
done
