#!/bin/bash

set -x

WDIR=data/sample_data.noise_analysis

tps=('01' '02')
surfs=('white' 'pial')

hemi='lh'

# Same settings as meancurvlong (which used l_curvature = 0, 30, 300, 3000)
l_curvature=3000
n_iters=30

# Cross-sectional
for tp in ${tps[@]} ; do
    invol=${WDIR}/mri.tp${tp}.mgz
    gwstats=${WDIR}/gwstats.tp${tp}.mgz

    for s in ${surfs[@]} ; do
        insurf=${WDIR}/$hemi.$s.tp${tp}.GT
        outsurf=${WDIR}/$hemi.$s.tp${tp}.cpptester

        python vertex_optimizer_claude.py \
               --insurf $insurf \
               --outsurf $outsurf \
               --invol $invol \
               --gwstats $gwstats \
               --l_intensity 1 \
               --l_spring 30 \
               --l_curvature $l_curvature \
               --max_dist 2 \
               --step_sz 1e-6 \
               --n_iters $n_iters \
               --$s --write_curv --gpu
    done
done
