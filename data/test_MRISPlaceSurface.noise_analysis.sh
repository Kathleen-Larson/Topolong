#!/bin/bash

set -x

WDIR=data/sample_data.noise_analysis

tps=('01' '02')
surfs=('white' 'pial')

hemi='lh'

# Cross-sectional
for tp in ${tps[@]} ; do
    invol=${WDIR}/mri.tp${tp}.mgz
    seg=${WDIR}/aseg.tp${tp}.mgz
    gwstats=${WDIR}/gwstats.tp${tp}.mgz

    for s in ${surfs[@]} ; do
	insurf=${WDIR}/lh.$s.tp${tp}.GT
	outsurf=${WDIR}/lh.$s.tp${tp}
	
	python vertex_optimizer.py \
	       --insurf $insurf \
	       --outsurf $outsurf \
	       --invol $invol \
	       --seg $seg \
	       --gwstats $gwstats \
	       --l_between_surf 0 \
	       --lr $lr \
	       --n_iters 100 \
	       --image_sigma 0.5 \
	       --write_curv \
	       --$s --lh --write_curv --gpu
    done
done


# Longitudinal (to-do)

