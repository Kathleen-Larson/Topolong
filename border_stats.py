import os, time
import numpy as np
import surfa as sf
import torch
import copy

import pandas as pd

import utils
from tensor_image import TensorImage

VALID_HEMIS = ['lh', 'rh']
VALID_SURFS = ['white', 'pial']

# --------------------------------------------------------------------------------------------------

class BorderStatsGenerator:
    def __init__(
            self,
            T1,                 # T1 image
            seg,                # Label map image to define borders
            tmesh=None,         # Input tensor mesh (if use_modes=True)
            wm=None,            # WM image
            lut=None,           # Lookup table for values in seg
            hemi='lh',          # hemisphere (lh or rh)
            csf_min=10.,        # Min value for CSF class
            csf_max=40.,        # Max value for CSF class
            gm_min=30.,         # Min GM value
            gm_max=95.,         # Max GM value
            gm_pial_min=40.,    # Min GM value at pial surface
            gm_pial_max=75.,    # Max GM value at pial surface
            gm_white_min=70.,   # Min GM value at white surface
            wm_max=120.,        # Max WM value
            wm_white_min=85.,   # Min WM value at white surface
            wm_white_max=105.,  # Max WM value at white surface
            variable_sigma=3.,  # Scaling parameter from AutoDetGWStats
            scale_down=0.2,     # Scaling parameter from AutoDetGWStats
            device=None,
    ):
        # Parse inputs
        self.lut = lut
        self.hemi = hemi if hemi in VALID_HEMIS else utils.fatal(
            f'[BorderStatsGenerator] error: must provide valid hemi ({hemi} was input)'
        )

        self.device = torch.device(
            'cuda' if device == 'gpu' and torch.cuda.is_available() else 'cpu'
        ) if not isinstance(device, torch.device) else device

        self.T1 = T1
        self.wm = wm
        self.seg = seg
        self.tmesh = tmesh
        
        # Template intensity values
        self.csf_min = csf_min
        self.csf_max = csf_max
        self.gm_min = gm_min
        self.gm_max = gm_max
        self.gm_white_min = gm_white_min
        self.gm_pial_min = gm_pial_min
        self.gm_pial_max = gm_pial_max
        self.wm_max = wm_max
        self.wm_white_min = wm_white_min
        self.wm_white_max = wm_white_max

        self.var_sigma = variable_sigma
        self.scale = scale_down
        
        # Get label values
        self.wm_labels = torch.tensor(
            utils.search_lut(lut, 'Cerebral-White-Matter')
        ).to(self.device)
        self.gm_labels = torch.tensor(
            utils.search_lut(lut, 'Cerebral-Cortex')
        ).to(self.device)
        
    def create_border_masks(self):
        """
        Create masks of tissue borders
        """
        # Set up dilation filter
        structuring_element = torch.ones((3,) * 3, dtype=torch.int)
        dilate_filter = utils.init_convolution(
            in_shape=self.seg.data.unsqueeze(dim=0).unsqueeze(dim=0).shape,
            out_shape=self.seg.data.unsqueeze(dim=0).unsqueeze(dim=0).shape,
            conv_weight_data=structuring_element,
            kernel_size=3,
            stride=1,
            padding=1,
            dilation=1,
            device=self.device,
        )

        # Tissue masks
        wm_mask = torch.isin(self.seg.data, self.wm_labels).to(self.seg.data.dtype)
        not_wm_mask = 1 - wm_mask
        
        gm_mask = torch.isin(self.seg.data, self.gm_labels).to(self.seg.data.dtype)
        csf_mask = torch.where(self.seg.data == 0, 1, 0).to(self.seg.data.dtype)
        
        # Get adjacent boundary voxels
        white_border = torch.logical_and(
            utils.apply_convolution(wm_mask, dilate_filter) > 0,
            utils.apply_convolution(not_wm_mask, dilate_filter) > 0
        ).to(torch.int)

        wm_white = wm_mask * white_border
        gm_white = not_wm_mask * white_border
        
        pial_border = torch.logical_and(
            utils.apply_convolution(gm_mask, dilate_filter) > 0,
            utils.apply_convolution(csf_mask, dilate_filter) > 0
        ).to(torch.int)

        gm_pial = gm_mask * pial_border
        csf_pial = csf_mask * pial_border

        return wm_white, gm_white, gm_pial, csf_pial
        
    def compute_border_stats(self, use_modes=True, gm_lo=None, gm_hi=None, which=None):
        """
        A simplified version of the FS AutoDetGMStats::AutoDetStats() function
        """

        if which is not None and which not in ['white', 'pial']:
            utils.fatal(
                '[BorderStatsGenerator.compute_border_stats()] error: must input which="white" or '
                'which="pial" if using (default is None)'
            )

        # Clip bright WM
        wm_mask = (
            self.wm.data >= 5 if self.wm is not None else torch.isin(self.seg.data, self.wm_labels)
        )
        T1 = torch.where(wm_mask & (self.T1.data > 110), 110, self.T1.data).to(self.T1.data.dtype)
        
        # Create masks of borders
        gm_lo = self.gm_min if gm_lo is None else gm_lo
        gm_hi = self.gm_max if gm_hi is None else gm_hi
        
        wm_white, gm_white, gm_pial, csf_pial = self.create_border_masks()

        wm_white[T1 < (gm_lo + gm_hi) / 2] = 0
        gm_white[torch.logical_or(T1 < gm_lo, T1 > gm_hi)] = 0
        
        # Compute statistics for gm/wm boundary
        wm_vals = T1[wm_white == 1]
        gm_vals = T1[gm_white == 1]

        wm_white_mean = wm_vals.mean().item()
        wm_white_std = wm_vals.std(correction=0).item()
        gm_white_mean = gm_vals.mean().item()
        gm_white_std = gm_vals.std(correction=0).item()
        
        # Class modes from samples 1mm inside (WM) and 1mm outside (GM) (if use_modes=True)
        if use_modes:
            T1_use_modes = copy.copy(self.T1)
            T1_use_modes.data = T1
            pts = self.tmesh.compute_points_along_normals(N=1, stepsize=1.)
            vals = T1_use_modes.interpolate(pts.to(self.device), geom='surf2vox')

            def hist_mode(v):
                v = v.round()
                return v[v != 0].mode().values.item()

            wm_white_mean = hist_mode(vals[:, 0])
            gm_white_mean = hist_mode(vals[:, 2])

        # Compute thresholds
        wm_white_min = gm_white_mean
        wm_white_max = wm_white_mean + wm_white_std
        gm_white_min = gm_white_mean - gm_white_std
        gm_pial_min = gm_white_mean - self.var_sigma * gm_white_std
        gm_pial_max = gm_white_mean - gm_white_std
        gm_max = wm_white_mean - wm_white_std
        gm_mid = (gm_max + gm_pial_min) / 2
        csf_max = gm_white_mean - max(0.5, self.var_sigma - 1.) * gm_white_std
        
        # Do sanity checks
        def sanity_check(val, targ, rnd=True):
            return val if val >= self.scale * targ else (
                round(self.scale * targ) if rnd else self.scale * targ
            )

        wm_white_min = sanity_check(wm_white_min, self.wm_white_min)
        wm_white_max = sanity_check(wm_white_max, self.wm_white_max)
        gm_white_min = sanity_check(gm_white_min, self.gm_white_min)
        gm_pial_min = sanity_check(gm_pial_min, self.gm_pial_min)
        gm_pial_max = sanity_check(gm_pial_max, self.gm_pial_max)
        gm_max = sanity_check(gm_max, self.gm_max)
        csf_max = sanity_check(csf_max, self.csf_max, rnd=False)

        # Compile output dictionary
        white_dict = {
            'border_hi': wm_white_max,
            'border_lo': wm_white_min,
            'outside_hi': wm_white_max,
            'outside_lo': gm_white_min,
            'inside_hi': self.wm_max
        }

        pial_dict = {
            'border_hi': gm_pial_max,
            'border_lo': gm_pial_min,
            'outside_hi': (csf_max + gm_pial_max) / 2,
            'outside_lo': self.csf_min,
            'inside_hi': gm_max
        }

        if which == 'white':
            return white_dict
        if which == 'pial':
            return pial_dict
        else:
            return white_dict, pial_dict
        
# with wm.mgz: white_mean = 96.7222 +/- 9.36334, gray_mean = 65.4349 +/- 12.1059


def parse_gwstats(fname, surf):
    df = pd.read_csv(fname, header=None, sep='\s+', index_col=0)

    borders_dict = {
        'border_hi': df.loc[f'{surf}_border_hi', 1].item(),
        'border_lo': df.loc[f'{surf}_border_low', 1].item(),
        'outside_hi': df.loc[f'{surf}_outside_hi', 1].item(),
        'outside_lo': df.loc[f'{surf}_outside_low', 1].item(),
        'inside_hi': df.loc[f'{surf}_inside_hi', 1].item()
    }
    return borders_dict
    
