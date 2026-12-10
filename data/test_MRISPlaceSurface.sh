#!/bin/bash

set -x

WDIR=data/sample_data

#surf='white'
surf='pial'

hemi='lh'

if [[ "$surf" == "pial" ]] ; then
    insurf=$WDIR/$hemi.white.base
    repulse_str="--repsurf ${insurf}"
    lr=1.0
else
    insurf=$WDIR/$hemi.orig.base
    repulse_str=""
    lr=0.1
fi

invol=$WDIR/brain.finalsurfs.noisy.mgz
seg=$WDIR/aseg.presurf.mgz
curv=$WDIR/$hemi.$surf.H.mean.mgz

outsurf=$WDIR/$hemi.$surf.test.no_smoothing

python vertex_optimizer.py \
       --insurf $insurf \
       --outsurf $outsurf \
       --invol $invol \
       --seg $seg \
       --curv $curv \
       $repulse_str \
       --lr $lr \
       --n_iters 100 \
       --$surf --$hemi --gpu
