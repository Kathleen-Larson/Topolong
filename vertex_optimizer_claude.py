import sys
import argparse
import numpy as np
import nibabel as nib
import surfa as sf
import torch

import utils
from tensor_mesh import TensorMesh
from tensor_image import TensorImage
from border_stats import parse_gwstats


# --------------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    # Data inputs
    parser.add_argument('-insurf', '--insurf', required=True,
                        help='path to input surface (--surf)')
    parser.add_argument('-outsurf', '--outsurf', required=True,
                        help='path to output surface (--o)')
    parser.add_argument('-invol', '--invol', required=True,
                        help='path to input volume (--vol, first arg)')
    parser.add_argument('-gwstats', '--gwstats', required=True,
                        help='path to autodet.gw.stats file (--vol, second arg)')
    parser.add_argument('-curv', '--curv',
                        help='path to target curvature, uses input surface if not set (--curv)')
    parser.add_argument('-label', '--label',
                        help='path to cortex label, verts far outside of it are reset (--label)')

    # Flags to specify target surface
    parser.add_argument('--white', action='store_true', help='Place WM/GM surface (default)')
    parser.add_argument('--pial', action='store_true', help='Place GM/CSF surface')

    # Weights for cost functions
    parser.add_argument('-l_intensity', '--l_intensity', type=float, default=1.,
                        help='intensity weight (--wI)')
    parser.add_argument('-l_spring', '--l_spring', type=float, default=30.,
                        help='normal + tangential spring weight (--wS)')
    parser.add_argument('-l_curvature', '--l_curvature', type=float, default=0.,
                        help='target mean curvature weight (--wH)')
    parser.add_argument('-l_target', '--l_target', type=float, default=0.,
                        help='target position weight (--wT)')

    # Optimizer parameters
    parser.add_argument('-n_iters', '--n_iters', type=int, default=1,
                        help='Number of line minimizations (--iters)')
    parser.add_argument('-step_sz', '--step_sz', type=float, default=0.1,
                        help='Line minimization step size (--linmin-step)')
    parser.add_argument('-max_dist', '--max_dist', type=float, default=5.,
                        help='Half of the max search distance for target intensities (--cbv-dist)')

    # Misc. params
    parser.add_argument('-noise', '--noise', type=float, default=0.,
                        help='Add uniform noise (+/- noise) along the input normals (--noise)')
    parser.add_argument('-seed', '--seed', type=int, default=53, help='Seed for noise (--seed)')
    parser.add_argument('-write_curv', '--write_curv', action='store_true',
                        help='Write mean curvature of output surface to <outsurf>.H.mgz '
                        '(--out-curv)')
    parser.add_argument('-write_init_curv', '--write_init_curv', action='store_true',
                        help='Write mean curvature of input surface to <outsurf>.H.init.mgz '
                        '(--init-curv)')
    parser.add_argument('-write_target', '--write_target', action='store_true',
                        help='Write target positions to <outsurf>.target (--target)')
    parser.add_argument('--gpu', action='store_true', help='Use GPU support')

    if len(sys.argv) < 2:
        parser.print_help()
        sys.exit(1)

    pargs = parser.parse_args()

    if pargs.pial and pargs.white:
        utils.fatal('error: must specify either --white or --pial (not both)')
    which_surf = 'pial' if pargs.pial else 'white'

    # Run optimizer
    opt = CPPTester(
        insurf=pargs.insurf,
        invol=pargs.invol,
        borders_dict=parse_gwstats(pargs.gwstats, surf=which_surf),
        surf=which_surf,
        target_curv=pargs.curv,
        label=pargs.label,
        l_intensity=pargs.l_intensity,
        l_spring=pargs.l_spring,
        l_curvature=pargs.l_curvature,
        l_target=pargs.l_target,
        max_dist=pargs.max_dist,
        device='gpu' if pargs.gpu else 'cpu',
        verbose=True
    )
    if pargs.write_init_curv:
        sf.Volume(opt.init_curvature.cpu().numpy()).save(f'{pargs.outsurf}.H.init.mgz')
    if pargs.noise > 0:
        opt.add_noise(pargs.noise, seed=pargs.seed)

    opt.linmin_optimize(max_steps=pargs.n_iters, step_sz=pargs.step_sz)

    # Write result
    opt.mesh.save(pargs.outsurf)

    if pargs.write_curv:
        curv = opt.tmesh.compute_mean_curvature()
        sf.Volume(curv.detach().cpu().numpy()).save(f'{pargs.outsurf}.H.mgz')

    if pargs.write_target:
        target_mesh = opt.mesh.copy()
        target_mesh.vertices = opt.target_pts.cpu().numpy()
        target_mesh.save(f'{pargs.outsurf}.target')


# --------------------------------------------------------------------------------------------------

class CPPTester:
    def __init__(
            self,
            insurf,
            invol,
            borders_dict,       # dict containing border intensities (from parse_gwstats)
            surf='white',       # surface (pial or white)
            target_curv=None,   # file containing target curvature (H0)
            label=None,         # cortex label, verts far outside are reset after optimization
            l_intensity=1.,     # weighting for intensity loss (wI)
            l_spring=30.,       # weighting for normal + tangential spring loss (wS)
            l_curvature=0.,     # weighting for target curvature loss (wH)
            l_target=0.,        # weighting for target position loss (wT)
            max_dist=5.,        # half of the max distance to search for target intensities
            device=None,
            verbose=False,
    ):
        """
        PyTorch version of cpptester.cpp. Costs are sums over all vertices (not means), and the
        gradients are the same hand-built "forces" that cpptester uses. The only exception is the
        curvature gradient, which is exact in cpptester and so is computed with autograd here.
        """
        self.device = torch.device(
            'cuda' if device == 'gpu' and torch.cuda.is_available() else 'cpu'
        ) if not isinstance(device, torch.device) else device

        self.verbose = verbose
        self.surf = surf
        self.borders_dict = borders_dict
        self.max_dist = max_dist
        self.smoothing_sigma = 2.

        # Same order that cpptester evaluates them (intensity/target both update target intensities)
        self.losses_dict = {
            'cost_curvature': l_curvature,
            'cost_intensity': l_intensity,
            'cost_spring': l_spring,
            'cost_target': l_target,
        }
        self.losses_dict = {func: weight for func, weight in self.losses_dict.items() if weight > 0}

        # Load data
        image = sf.load_volume(invol)
        self.timage = TensorImage(image, device=self.device)
        self.mesh = sf.load_mesh(insurf).convert(space='surface', geometry=image.geom)
        self.tmesh = TensorMesh(
            mesh=self.mesh, device=self.device, compute_proximity_tree=False
        )

        # Line search steps are tiny, so use double precision like cpptester
        self.tmesh.verts = self.tmesh.verts.double().requires_grad_()
        self.tmesh._update_vert_properties()

        # Input positions/normals. cpptester never updates vertex->nx, so the springs and target
        # intensity search always use the normals of the input surface
        self.init_verts = self.tmesh.verts.detach().clone()
        self.init_norms = self.tmesh.vert_norms.detach().clone()

        # Target intensities start at 0 and are kept if a later search doesn't find a new one
        self.target_intensities = torch.zeros(
            self.tmesh.nverts, dtype=torch.double, device=self.device
        )
        self.target_pts = self.init_verts.clone()

        # Target curvature
        self.init_curvature = self.tmesh.compute_mean_curvature().detach()
        self.target_curvature = self.init_curvature if target_curv is None else torch.tensor(
            sf.load_volume(target_curv).data.astype(np.float64).reshape(-1, 1), device=self.device
        )

        # Verts to keep after optimization (label dilated twice by 2 hop neighbors)
        self.label_mask = None
        if label is not None:
            self.label_mask = torch.zeros(self.tmesh.nverts, dtype=torch.bool, device=self.device)
            self.label_mask[torch.tensor(nib.freesurfer.read_label(label)).long()] = True
            nbrs = self.tmesh.vert_neighbors_2hop
            for _ in range(2):
                self.label_mask = (self.label_mask[nbrs] & (nbrs > -1)).any(dim=1)

    def add_noise(self, noise, seed=53):
        """
        Add uniform noise to each vertex coordinate, scaled by the vertex normal
        """
        torch.manual_seed(seed)
        noise = 2. * noise * (torch.rand_like(self.init_verts) - 0.5) * self.init_norms
        with torch.no_grad():
            self.tmesh._update_vert_properties(self.init_verts + noise)

    @torch.no_grad()
    def _calculate_target_intensities(self, n_avg_iters=0, chunk_sz=10000):
        """
        Finds target intensity/position along the input normal of each vertex. This is doing what
        MRIScomputeBorderValues_new() does (in utils/mrisurf_mri.cpp), called from CBV()
        """
        border_lo, border_hi = self.borders_dict['border_lo'], self.borders_dict['border_hi']
        outside_lo, outside_hi = self.borders_dict['outside_lo'], self.borders_dict['outside_hi']
        inside_hi = self.borders_dict['inside_hi']

        max_dist = 2. * self.max_dist
        step_sz = self.timage.voxsize[0].item() / 2.
        step_sz_up = 0.1
        offset = int(round(1. / step_sz_up))    # 1mm look ahead

        pos = step_sz * torch.arange(int(np.ceil(max_dist / step_sz)), device=self.device)

        for idxs in torch.arange(self.tmesh.nverts, device=self.device).split(chunk_sz):
            X, N = self.tmesh.verts[idxs], self.init_norms[idxs]
            orig_dist = ((X - self.init_verts[idxs]) * N).sum(dim=-1, keepdim=True).abs()

            # Functions to sample intensity/derivative at distances (n x n_pts) along the normals
            def sample(dist, rows=slice(None)):
                pts = X[rows].unsqueeze(dim=1) + dist.unsqueeze(dim=-1) * N[rows].unsqueeze(dim=1)
                return self.timage.interpolate(pts)

            def sample_derivative(dist, mask, sigma, rows=None):
                rows = torch.arange(len(X), device=self.device) if rows is None else rows
                i, j = torch.where(mask)
                pts = X[rows[i]] + dist[i, j].unsqueeze(dim=-1) * N[rows[i]]
                g = torch.zeros(mask.shape, device=self.device)
                g[i, j] = self.timage._interp_derivative(
                    pts.unsqueeze(dim=1), N[rows[i]], sigma=sigma
                ).squeeze(dim=1).float()
                return g

            # Find search range where intensities decrease outwards, increasing sigma if not found
            in_dist = torch.full((len(X),), step_sz / 2., dtype=X.dtype, device=self.device)
            out_dist = -in_dist
            remaining_idxs = torch.arange(len(X), device=self.device)
            sigma = self.smoothing_sigma

            while len(remaining_idxs) > 0 and sigma <= 10 * self.smoothing_sigma:
                n_steps = []
                for sign in [-1, 1]:
                    dist = (sign * pos).expand(len(remaining_idxs), -1)
                    I = sample(dist, rows=remaining_idxs)
                    ok = (I <= border_hi) if sign < 0 else (I >= border_lo)
                    ok &= (pos + orig_dist[remaining_idxs]) <= max_dist
                    ok = ok.cumprod(dim=1).bool()
                    ok &= sample_derivative(dist, ok, sigma, rows=remaining_idxs) < 0
                    n_steps.append(ok.cumprod(dim=1).sum(dim=1).double())

                in_dist[remaining_idxs] = -step_sz * n_steps[0] + step_sz / 2.
                out_dist[remaining_idxs] = step_sz * n_steps[1] - step_sz / 2.
                remaining_idxs = remaining_idxs[(n_steps[0] == 0) & (n_steps[1] == 0)]
                sigma *= 2

            # Upsampled intensity profiles, w/ one extra point inside and 1mm extra outside
            n_pts = max(int(round((out_dist - in_dist).max().item() / step_sz_up)) + 1, 1)
            dist = in_dist.unsqueeze(dim=1) + step_sz_up * torch.arange(
                -1, n_pts + offset, device=self.device
            )
            I = sample(dist)
            I_prev, I_next, I_ahead = I[:, :n_pts], I[:, 2:(n_pts + 2)], I[:, (offset + 1):]
            I, pos_up = I[:, 1:(n_pts + 1)], dist[:, 1:(n_pts + 1)]

            valid = pos_up <= out_dist.unsqueeze(dim=1) + 1e-3
            valid &= (I_prev < inside_hi) & (I_prev >= border_lo)
            candidate = valid & (I >= border_lo) & (I <= border_hi)
            candidate &= (I_ahead >= outside_lo) & (I_ahead <= min(border_hi, outside_hi))

            # Gradient magnitude at candidate points and the points on either side of them
            mask = torch.zeros((len(X), n_pts + 2), dtype=torch.bool, device=self.device)
            for i in range(3):
                mask[:, i:(n_pts + i)] |= candidate
            g = sample_derivative(dist[:, :(n_pts + 2)], mask, self.smoothing_sigma).abs()
            g_prev, g, g_next = g[:, :n_pts], g[:, 1:(n_pts + 1)], g[:, 2:]
            if self.surf == 'pial':
                g_next = torch.where(I_next < border_lo, 0, g_next)

            # Use the largest local max, or just the largest gradient if there isn't one
            is_local_max = candidate & (g > g_prev) & (g > g_next)
            found_local_max = is_local_max.any(dim=1)
            candidate = torch.where(found_local_max.unsqueeze(dim=1), is_local_max, candidate)
            found = candidate.any(dim=1)

            rows = torch.arange(len(X), device=self.device)
            target_idxs = torch.where(candidate, g, -1).argmax(dim=1)
            target_dist = pos_up[rows, target_idxs]

            # Ignore gradients that aren't a local max if the next 2mm could all be GM (pial only)
            if self.surf == 'pial':
                I_out = sample(
                    target_dist.unsqueeze(dim=1) + step_sz_up * torch.arange(20, device=self.device)
                )
                all_gm = ((I_out >= outside_hi) & (I_out <= border_hi)).all(dim=1)
                found &= ~(all_gm & ~found_local_max & (target_dist > 0))

            # If nothing was found use the lowest intensity, or keep the old target if out of range
            min_idxs = torch.where(valid, I, torch.inf).argmin(dim=1)
            target_idxs = torch.where(found, target_idxs, min_idxs)
            found |= valid.any(dim=1)

            self.target_intensities[idxs] = torch.where(
                found, I[rows, target_idxs].clamp(min=border_lo).double(),
                self.target_intensities[idxs]
            )
            target_dist = torch.where(found, pos_up[rows, target_idxs], 0)
            self.target_pts[idxs] = X + target_dist.unsqueeze(dim=1) * N

        # Average values across neighbors
        if n_avg_iters > 0:
            self.target_intensities = self.tmesh.smooth_over_neighbors(
                self.target_intensities, mask=torch.ones_like(self.target_intensities).bool(),
                N_avgs=n_avg_iters, n_hops=1, signed=False
            ).squeeze(dim=-1)

    # COST FUNCTIONS -------------------------------------------------------------------------------

    def cost_curvature(self, compute_grad=False):
        """
        Squared difference from target mean curvature (HCost/HCostJ)
        """
        eps = self.tmesh.compute_mean_curvature() - self.target_curvature
        cost = (eps ** 2).sum()
        grad = torch.autograd.grad(cost, self.tmesh.verts)[0] if compute_grad else None

        return cost.item(), grad

    @torch.no_grad()
    def cost_intensity(self, compute_grad=False):
        """
        Squared difference from target intensity (IntensityCostAndGrad). The target intensities are
        only updated when computing the gradient, so they are constant during a line search
        """
        if compute_grad:
            self._calculate_target_intensities(n_avg_iters=2)

        X, N = self.tmesh.verts, self.tmesh.vert_norms
        delta_I = self.timage.interpolate(X).squeeze(dim=0) - self.target_intensities
        cost = (delta_I ** 2).sum()

        # Push along the normal, scaled by the image slope over 1mm
        grad = None
        if compute_grad:
            I_out = self.timage.interpolate(X + 0.5 * N).squeeze(dim=0)
            I_in = self.timage.interpolate(X - 0.5 * N).squeeze(dim=0)
            grad = (delta_I * (I_out - I_in)).unsqueeze(dim=-1) * N

        return cost.item(), grad

    @torch.no_grad()
    def cost_spring(self, compute_grad=False):
        """
        Normal + tangential spring (NTSpringCG). Note this copies two things from cpptester that are
        probably not intended: the projection onto the normal is component-wise (s * N instead of
        (s . N) * N), and the "gradient" is +s, but the real one points in the direction of -s
        """
        N = self.init_norms
        n_nbrs = (self.tmesh.vert_nneighbors_1hop - 1).unsqueeze(dim=-1)
        s = self.tmesh.neighbor_displacements(pair_type='1hop', return_mask=False).sum(dim=1)

        spring_N = (s / n_nbrs) * N
        spring_T = spring_N - spring_N.sum(dim=-1, keepdim=True) * N
        cost = (spring_N ** 2).sum() + (spring_T ** 2).sum()

        return cost.item(), spring_N + spring_T

    @torch.no_grad()
    def cost_target(self, compute_grad=False):
        """
        Squared distance to target positions, w/ a unit length gradient (TargetSurfCG)
        """
        self._calculate_target_intensities()
        disps = self.tmesh.verts - self.target_pts
        dists = disps.norm(dim=-1, keepdim=True)

        return (dists ** 2).sum().item(), disps / (dists + torch.finfo(torch.float).eps)

    def evaluate(self, X, compute_grad=False):
        """
        Weighted sum of all costs (and gradients) at vertex positions X. This is both Evaluate and
        EvaluateWithGradient
        """
        with torch.set_grad_enabled(compute_grad):
            self.tmesh._update_vert_properties(X)

            L_total, grad_total = 0., torch.zeros_like(X)
            self.loss_str = ''
            for func, weight in self.losses_dict.items():
                loss, grad = getattr(self, func)(compute_grad)
                L_total += weight * loss
                if compute_grad:
                    grad_total += weight * grad
                self.loss_str += f' {"_".join(func.split("_")[1:])}={loss:.6e}'

        return L_total, grad_total

    # OPTIMIZER ------------------------------------------------------------------------------------

    def linmin_optimize(self, max_steps=1, step_sz=0.1, n_line_steps=20):
        """
        Line minimization (LinMin). Each iteration computes the gradient once, then steps along it
        in both directions while the cost decreases and keeps the best one. Each step starts from
        the previous one (not from X), so step sizes grow. This is what cpptester does, since
        Evaluate overwrites the same matrix (fs.vxyz) that LinMin is stepping from
        """
        X = self.tmesh.verts.detach().clone()

        for i in range(max_steps):
            L_init, g = self.evaluate(X, compute_grad=True)
            if self.verbose:
                print(f'Iteration {i + 1}: Loss = {L_init:.6e},{self.loss_str}')

            # L_min isn't reset each iteration, even though the target intensities have changed
            L_min = L_init if i == 0 else L_min
            L_prev = L_init
            X_min, X_step = X, X
            step, best_step = 0, 0

            for direction in [-1, 1]:
                for n in range(1, n_line_steps):
                    step += direction * n
                    X_step = X - step * step_sz * g
                    L_step, _ = self.evaluate(X_step)
                    if L_step < L_min:
                        L_min, X_min, best_step = L_step, X_step, step
                    elif L_step > L_prev:
                        break
                    L_prev = L_step

            if self.verbose:
                disp = (X_min - X).norm(dim=-1)
                print(f'  best step {best_step}, loss = {L_min:.6e}, '
                      f'disp median {disp.median():.4f} max {disp.max():.4f} mm')
            X = X_min

        # Reset verts outside of label
        if self.label_mask is not None:
            X = torch.where(self.label_mask.unsqueeze(dim=-1), X, self.init_verts)

        with torch.no_grad():
            self.tmesh._update_vert_properties(X)


# --------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    main()
