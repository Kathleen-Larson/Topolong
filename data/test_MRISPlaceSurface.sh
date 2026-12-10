#!/bin/bash

set -x

WDIR=data/sample_data

#surf='white'
surf='pial'

hemi='lh'

if [[ "$surf" == "pial" ]] ; then
    insurf=$WDIR/$hemi.white
    repulse_str="--repsurf ${insurf}"
else
    insurf=$WDIR/$hemi.orig
    repulse_str=""
fi

invol=$WDIR/brain.finalsurfs.noisy.mgz
seg=$WDIR/aseg.presurf.mgz
curv=$WDIR/$hemi.$surf.H.mean.mgz

outsurf=$WDIR/$hemi.$surf.test

python vertex_optimizer.py \
       --insurf $insurf \
       --outsurf $outsurf \
       --invol $invol \
       --seg $seg \
       --curv $curv \
       $repulse_str \
       --$surf --$hemi
