import os
import surfa as sf
import numpy as np
import functools
import time

from scipy.spatial import cKDTree

import torch
import torch.nn as nn

import utils

eps = 1e-8

#---------------------------------------------------------------------------------------------------

class TensorMesh:
    def __init__(
            self,
            mesh,
            device=None,
            compute_proximity_tree=True,
            verts_requires_grad=False,
    ):
        """
        Triangular mesh topology represented by tensors of vertices and faces. This class is based
        almost entirely on surfa.mesh, but with tensors instead of numpy arrays for gpu support.
        """
        self.device = torch.device(
            'cuda' if device == 'gpu' and torch.cuda.is_available() else 'cpu'
        ) if not isinstance(device, torch.device) else device
        
        # Store data from mesh
        self.mesh = mesh
        self.verts = torch.tensor(mesh.vertices, dtype=torch.float, device=self.device)
        self.tris = torch.tensor(mesh.faces, dtype=torch.long, device=self.device)
        
        if verts_requires_grad:
            self.verts.requires_grad = True

        self.nverts = len(mesh.vertices)
        self.ntris = len(mesh.faces)
        self.ndims = self.verts.shape[1]
        self.geom = mesh.geom
                
        # Get triangles containing each vertex
        self._compute_vert_tris()
        
        # Get one-/two-hop neighbors for each vertex
        self._compute_neighbors()

        # Get LUT for each vertex containing non-neighbors within a min distance
        if compute_proximity_tree:
            self._compute_proximity_tree()
            
        # Set everything to correct device and compute vertex properties
        self._update_vert_properties()
        self.rip_verts_flag = None

        # 
        with torch.no_grad():
            self.is_initial_intersection = self.detect_self_intersections()
            

    #-----------------------------------------------------------------------------------------------
    """
    Functions that probably only need to be run at initialization (unless the mesh structure changes
    significantly for some reason).
    """

    def _compute_vert_tris(self):
        """
        Get all triangles containing each vertex (and its indices w/in the tri data)
        """
        # Sort flattened tris by vertex
        tris_by_vert = self.tris.flatten()
        order = torch.argsort(tris_by_vert, stable=True)
        tris_by_vert = tris_by_vert[order]

        counts = torch.bincount(tris_by_vert, minlength=self.nverts)
        col = (
            torch.arange(tris_by_vert.numel(), device=self.device)
            - (torch.cumsum(counts, dim=0) - counts)[tris_by_vert]
        )

        # Pack into tensors (-1 padded)
        self.vert_tris = torch.full(
            (self.nverts, counts.max().item()), -1, dtype=torch.long, device=self.device
        )
        self.vert_tris[tris_by_vert, col] = order // 3

        self.vert_tri_idxs = torch.full_like(self.vert_tris, -1)
        self.vert_tri_idxs[tris_by_vert, col] = order % 3
        
    def _compute_neighbors(self):
        """
        Get lists of 1 and 2 hop neighbors
        """
        nv = self.nverts

        # Function to map each neighbor vertex id to its center vertex id
        def pack(keys):
            keys = torch.unique(keys)
            rows, nbrs = keys // nv, keys % nv
            rows, nbrs = rows[rows != nbrs], nbrs[rows != nbrs]
            counts = torch.bincount(rows, minlength=nv)
            col = (
                torch.arange(rows.numel(), device=self.device)
                - (torch.cumsum(counts, 0) - counts)[rows]
            )
            out = torch.full(
                (nv, counts.max().item() + 1), -1, dtype=torch.long, device=self.device
            )
            out[:, 0] = torch.arange(nv, device=self.device)
            out[rows, col + 1] = nbrs
            return out
        
        # One-hop neighbors
        self.vert_neighbors_1hop = pack(
            (self.tris[:, :, None] * nv + self.tris[:, None, :]).flatten()
        )
        self.vert_nneighbors_1hop = (self.vert_neighbors_1hop != -1).sum(dim=1)

        # Two-hop neighbors
        nbrs2 = self.vert_neighbors_1hop[self.vert_neighbors_1hop.clamp(min=0)]
        valid = (self.vert_neighbors_1hop > -1).unsqueeze(dim=-1) & (nbrs2 > -1)
        centers = torch.arange(nv, device=self.device)[:, None, None].expand_as(nbrs2)
        self.vert_neighbors_2hop = pack((centers * nv + nbrs2)[valid])
        self.vert_nneighbors_2hop = (self.vert_neighbors_2hop != -1).sum(dim=1)

    def _compute_proximity_tree(self):
        """
        Get all vertices within a certain distance (defined by a percentage of the mesh bounding 
        box) from center vertex, excluding 1 hop neighbors
        """
        
        # Get all vertex pairs within radius
        max_dist = 1.0
        V = self.verts.detach().cpu().numpy()
        pairs = torch.as_tensor(
            cKDTree(V).query_pairs(max_dist, output_type='ndarray'), device=self.device
        ).long()

        # Remove neighbors
        nbrs = self.vert_neighbors_1hop
        pairs = pairs[~(nbrs[pairs[:, 0]] == pairs[:, 1:]).any(dim=1)]
        i = torch.cat([pairs[:, 0], pairs[:, 1]])
        j = torch.cat([pairs[:, 1], pairs[:, 0]])
        
        # Pack into padded tensor
        order = torch.argsort(i, stable=True)
        i, j = i[order], j[order]
        counts = torch.bincount(i, minlength=self.nverts)
        starts = torch.cumsum(counts, dim=0) - counts
        col = torch.arange(i.numel(), device=self.device) - starts[i]

        self.vert_proximity_tree = torch.full(
            (self.nverts, max(counts.max().item(), 1)), -1, dtype=torch.long, device=self.device
        )
        self.vert_proximity_tree[i, col] = j
        
        self.vert_nproximity = (self.vert_proximity_tree != -1).sum(dim=1)
        self.max_vert_nproximity = self.vert_nproximity.max().item()

    def _freeze_verts(self, freeze_idxs=None):
        """
        Takes an array of indices and stores them as frozen/ripped verts. These vertex indices will
        be avoided in spring energy computations.
        """
        self.rip_verts_flag = torch.zeros((self.nverts,), dtype=bool, device=self.verts.device)
        if freeze_idxs is not None and self.rip_verts_flag is not None:
            self.rip_verts_flag[freeze_idxs] = True
        
    #-----------------------------------------------------------------------------------------------
    """
    Functions to compute properties that should be recalculated each time the mesh vertices are 
    updated. To change the mesh vertices, use the TensorMesh._update_verts() function (do NOT use 
    "tmesh.verts = <new_verts>", as this will not recompute everything.
    """
    
    def _compute_edge_lengths(self):
        """
        Lengths of edges of triangle faces
        """
        edges = self.tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 3, 2)
        self.edge_lengths = (
            (self.verts[edges[..., 1]] - self.verts[edges[..., 0]]) ** 2
        ).sum(dim=2).sqrt()

    def _compute_vert_norms(self):
        """
        Compute vertex normals
        """
        # Get face edges (consistent w/ surfa notation)
        T = self.verts[self.tris]
        e1 = T[:, 1, :] - T[:, 0, :]
        e2 = T[:, 2, :] - T[:, 1, :]
        e3 = T[:, 2, :] - T[:, 0, :]

        e1 = e1 / utils._norm(e1, dim=1)
        e2 = e2 / utils._norm(e2, dim=1)
        e3 = e3 / utils._norm(e3, dim=1)

        # Face normals and angles corresponding to each vertex
        tri_norms = torch.cross(e1, e2, dim=-1)
        self.tri_norms = tri_norms / utils._norm(tri_norms, dim=1)

        M1 = torch.stack([e3, -e1, e2], dim=1)
        M2 = torch.stack([e1, e2, e3], dim=1)
        self.tri_angles = torch.arccos(
            utils._dot(M1, M2, dim=-1) / (utils._norm(M1, dim=-1) * utils._norm(M2, dim=-1))
        ).squeeze()

        # Reshape normals/angles to be vertex encoded
        valid = (self.vert_tris > -1).unsqueeze(dim=-1)
        vert_tris = torch.where(self.vert_tris > -1, self.vert_tris, self.vert_tris[:, :1])
        vert_norms = torch.where(valid, self.tri_norms[vert_tris], 0).sum(dim=1)
        self.vert_norms = (vert_norms / utils._norm(vert_norms, dim=1)).squeeze()
             
    def _compute_vert_tangents(self):
        """
        Compute the tangent vectors for each vertex (used in curvature and spring energy 
        calculations)
        """
        # Permute/cross normal vector
        N = self.vert_norms
        vec1 = torch.linalg.cross(N, torch.stack([N[..., 1], N[..., 2], N[..., 0]], dim=-1))
        vec2  = torch.linalg.cross(N, torch.stack([N[..., 1], -N[..., 2], N[..., 0]], dim=-1))

        # Tangents
        e1 = torch.where(torch.linalg.norm(vec1, keepdims=True, dim=-1) < 0.001, vec2, vec1)
        e2 = torch.linalg.cross(N, e1)

        # Normalize
        self.vert_tangents0 = e1 / utils._norm(e1, dim=1)
        self.vert_tangents1 = e2 / utils._norm(e2, dim=1)

    def _update_vert_properties(self, X=None):
        """
        Update the mesh vertices and associated properties
        """
        if X is not None:
            self.verts.data.copy_(X.data)

        self.mesh.vertices = self.verts.detach().cpu()
        
        self._compute_vert_norms()
        self._compute_vert_tangents()

    #-----------------------------------------------------------------------------------------------
    """
    Other functions
    """

    def compute_mean_curvature(self):
        """
        Mean curvature
        """
        M, valid = self.neighbor_displacements(pair_type='2hop', return_mask=True)
        valid[:, 0] = 0

        u = (M * self.vert_tangents0.unsqueeze(dim=1)).sum(dim=-1, keepdims=True)
        v = (M * self.vert_tangents1.unsqueeze(dim=1)).sum(dim=-1, keepdims=True)
        w = (M * self.vert_norms.unsqueeze(dim=1)).sum(dim=-1, keepdims=True)

        B = utils.GLM(torch.cat([u * u, 2 * u * v, v * v], dim=-1), w)
        curv = (B[:, 0] + B[:, 2])

        return curv
    
    def compute_points_along_normals(self, N=5, stepsize=0.5, direction='both', offset=False):
        """
        Computes a series of points extending along vertex normals
        """
        arr = torch.linspace(
            start=(-stepsize * N if direction in ['both', 'in'] else 0),
            end=(stepsize * N if direction in ['both', 'out'] else 0),
            steps=(N * 2 + 1 if direction == 'both' else N + 1),
            dtype=torch.float, device=self.device
        )
        arr = torch.cat(
            [arr - (stepsize / 2), (arr[-1] + (stepsize / 2)).unsqueeze(dim=0)]
        ) if offset else arr

        vert_norm_points = self.verts.unsqueeze(-1).detach() + (
            self.vert_norms.detach().unsqueeze(-1) * arr.unsqueeze(0)
        )
        return vert_norm_points.transpose(1, 2)

    def detect_self_intersections(self, X=None, exclude_initial=False):
        """
        Detects self-intersections in the mesh using the Moller-Trumbore ray-triangle intersection 
        algorithm. Returns a boolean array flagging all vertices defining bad triangles.
        """
        # Function to check if the edges in triA intersect with triB
        def MollerTrumboreRayTriangle(A, B, eps=1e-8):
            b0, e1, e2 = B[:, 0], B[:, 1] - B[:, 0], B[:, 2] - B[:, 0]
            hits = torch.zeros(A.shape[0], dtype=torch.bool, device=A.device)

            for i, j in ((0, 1), (1, 2), (2, 0)):
                ai, eij = A[:, i], A[:, j] - A[:, i]
                h = torch.linalg.cross(eij, e2, dim=-1)
                det = (e1 * h).sum(dim=-1)
                ok = det.abs() > eps
                inv = 1. / torch.where(ok, det, torch.ones_like(det))

                s = ai - b0
                u = inv * (s * h).sum(dim=-1)
                q = torch.linalg.cross(s, e1, dim=-1)
                v = inv * (eij * q).sum(dim=-1)
                t = inv * (e2 * q).sum(dim=-1)

                hits |= (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1))

            return hits                

        # Find all centroids within reach of each other
        V = self.verts.detach() if X is None else X.detach()
        T = V[self.tris]
        dist = (2. / 3.) * (T[:, [1, 2, 0]] - T).norm(dim=-1).max(dim=1).values
        C = T.mean(dim=1)

        d = min(2. * dist.max().item(), 6.)

        pairs = torch.as_tensor(
            cKDTree(C.cpu().numpy()).query_pairs(d, output_type='ndarray'), device=self.device
        ).long()
        tidxs_A, tidxs_B = pairs[:, 0], pairs[:, 1]

        # Exclude tris that are too far apart
        valid = (C[tidxs_A] - C[tidxs_B]).norm(dim=-1) <= (dist[tidxs_A] + dist[tidxs_B])
        tidxs_A, tidxs_B = tidxs_A[valid], tidxs_B[valid]

        # Exclude tris that are adjacent or fully ripped
        valid = ~(
            self.tris[tidxs_A].unsqueeze(dim=2) == self.tris[tidxs_B].unsqueeze(dim=1)
        ).flatten(1).any(dim=1)

        if self.rip_verts_flag is not None:
            rip_tris = self.rip_verts_flag[self.tris].all(dim=1)
            valid &= ~(rip_tris[tidxs_A] & rip_tris[tidxs_B])
        
        tidxs_A, tidxs_B = tidxs_A[valid], tidxs_B[valid]

        # Search if tris1 intersects with tris2 and vice versa
        hits = (
            MollerTrumboreRayTriangle(T[tidxs_A], T[tidxs_B])
            | MollerTrumboreRayTriangle(T[tidxs_B], T[tidxs_A])
        )
        if not hits.any():
            return torch.zeros(self.nverts, dtype=torch.bool).to(self.device)
        
        # Flag vertices of bad triangles
        bad_tris = torch.cat([tidxs_A[hits], tidxs_B[hits]])
        bad_verts_flag = torch.zeros(self.nverts, dtype=torch.bool, device=self.device)
        bad_verts_flag[self.tris[bad_tris].flatten()] = True
        
        if exclude_initial:
            bad_verts_flag &= ~self.is_initial_intersection

        return bad_verts_flag

    def neighbor_displacements(self, pair_type, exclude_ripped=False, return_mask=True):
        """
        Compute the distance vectors between each vertex and the set of either:
        1. 1-hop neigbors (pair_type == '1hop')
        2. 2-hop neighbors (pair_type == '2hop')
        3. Proximity tree adjacency (pair_type == 'prox')
        TO-DO: double check if exclude_center is actually necessary
        """
        # Get correct neighbor adjacency
        if pair_type == '1hop':
            neighbors = self.vert_neighbors_1hop
        elif pair_type == '2hop':
            neighbors = self.vert_neighbors_2hop
        elif pair_type == 'prox':
            neighbors = self.vert_proximity_tree

        valid_neighbors = neighbors > -1
        
        # Exclude ripped (if flagged)
        if exclude_ripped:
            valid_neighbors &= (~self.rip_verts_flag)[neighbors]
            valid_neighbors[self.rip_verts_flag] = False

        # Distance calculation
        rows = torch.arange(self.nverts, device=self.device).unsqueeze(dim=1)
        disps = torch.where(
            valid_neighbors.unsqueeze(dim=-1),
            self.verts[torch.where(valid_neighbors, neighbors, rows)] - self.verts.unsqueeze(dim=1),
            0
        )

        """
        V0 = utils._expand(self.verts, unsqueeze_dims=(1,), repeats=(1, nneighbors, 1))
        Vn = torch.where(
            utils._expand(valid_neighbors, unsqueeze_dims=(-1,), repeats=(1, 1, self.ndims)),
            self.verts[neighbors], V0
        )
        """
        
        if return_mask:
            return disps, valid_neighbors.clone()
        else:
            return disps

    def smooth_over_neighbors(
            self, vec, mask, N_avgs=1, n_hops=1, signed=True, start_idx=0, remove_outliers=False
    ):
        """
        Smooth an input array over neighbors
        """
        if vec.shape[0] != self.nverts:
            utils.fatal('smooth_over_neighbors requires input with vec.shape[0] == nverts')
        if len(vec.shape) < 2:
            vec = vec.unsqueeze(dim=-1)

        # Remove outliers?
        if remove_outliers:
            is_outlier = (
                (vec > (vec[mask].mean() + 2 * vec[mask].std()))
                | (vec < (vec[mask].mean() - 2 * vec[mask].std()))
            )
            mask = mask & (~is_outlier).squeeze()

        # Parse valid neighbors
        neighbors = self.vert_neighbors_2hop if n_hops == 2 else self.vert_neighbors_1hop
        valid_neighbors = torch.where(
            (neighbors > -1) & mask.unsqueeze(dim=-1), mask[neighbors], False
        ).unsqueeze(dim=-1)
        
        if start_idx > 0:
            valid_neighbors[:, :start_idx] = False
            
        # Iterative smoothing
        for _ in range(N_avgs):
            signed_mask = (
                valid_neighbors & (
                    (vec[neighbors] * vec.unsqueeze(dim=1)).sum(dim=-1, keepdims=True) >= 0
                ) if signed
                else valid_neighbors
            )
            n_valid = signed_mask.sum(dim=1).clamp(1)
            vec = torch.where(signed_mask, vec[neighbors], 0).sum(dim=1) / n_valid
        
        if remove_outliers:
            vec[is_outlier] = vec[mask].mean()

        return vec

    def smooth_verts(self, X=None, n_iters=1, idxs=None, exclude_ripped=True):
        """
        Laplacian smoothing of mesh. If idxs is not None, only do smoothing with those vertices.
        """
        with torch.no_grad():
            X = (self.verts if X is None else X).detach().clone()

            # Vertices to smooth
            idxs = torch.arange(self.nverts, device=self.device) if idxs is None else idxs
            if exclude_ripped and self.rip_verts_flag is not None:
                idxs = idxs[~self.rip_verts_flag[idxs]]

            # Iterative Laplacian smoothing
            nbrs = self.vert_neighbors_1hop[idxs]
            valid = ((nbrs > -1) & (nbrs != idxs.unsqueeze(dim=-1))).unsqueeze(dim=-1)
            N = valid.sum(dim=1).clamp(min=1)
        
            for _ in range(n_iters):
                X[idxs] = (X[nbrs] * valid).sum(dim=1) / N

        return X
