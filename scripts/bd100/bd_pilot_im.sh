#!/bin/bash
# bd_pilot_im.sh <name> <slot>: one image-trained pilot LoRA on one A100, then exit
P=/work/dec4/bd100; sed -e "s#bd_work.py \$2#bd_pilot_im.py $2#" $P/bd_worker.sh > /tmp/w.sh; [ "$(grep -c "bd_pilot_im.py $2" /tmp/w.sh)" = 1 ] || exit 9
bash /tmp/w.sh $1 pilot_im_$2
