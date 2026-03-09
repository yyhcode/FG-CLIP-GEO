cd /home/YYH/GeoText/FG-CLIP-GEO

nohup bash -c "
source ~/.bashrc
conda activate FGCLIP2
bash scripts/train/finetune_geotext.sh
" > logs/finetune_geotext_$(date +%Y%m%d_%H%M%S).log 2>&1 &