"""Defines the main REPEX class for path handling and permanent calc."""
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
import traceback

import numpy as np
import itertools
# import tomli_w
from numpy.random import default_rng
import matplotlib.pyplot as plt


from infretis.classes.repex import REPEX_state, spawn_rng
from infretis.tools.performance_profiler import global_profiler


# simple decorator to wrap expensive methods

def profiled(fn):
    def wrapper(*args, **kwargs):
        with global_profiler.profile_operation(fn.__name__):
            return fn(*args, **kwargs)
    return wrapper
from infretis.classes.engines.factory import assign_engines
from infretis.classes.formatter import PathStorage
from infretis.core.core import make_dirs
from infretis.core.tis import calc_cv_vector

logger = logging.getLogger("main")  # pylint: disable=invalid-name
logger.addHandler(logging.NullHandler())
DATE_FORMAT = "%Y.%m.%d %H:%M:%S"


class REPEX_state_staple(REPEX_state):
    """Define the REPPEX object."""

    def __init__(self, config, minus=False):
        """Initiate REPEX given confic dict from *toml file."""
        super().__init__(config, minus=True)
        
        # Record simulation start time (was a class-level variable in the old
        # base REPEX_state; kept here so pattern_header() can reference it).
        self.start_time = time.time()

        # Restore the delete_old queue from restart.toml so paths queued
        # before a restart are still cleaned up afterwards.
        self.pn_olds = {
            str(pn): {"adress": list(dic["adress"]), "max_op": list(dic["max_op"])}
            for pn, dic in config["current"].get("pn_olds", {}).items()
        }

        # Enable visual validation by default (can be disabled in config)
        self.visual_validation = config.get("output", {}).get("visual_validation", False)
        
        # Disable infinite swap for STAPLE by default (can be re-enabled in config)
        # This prevents weird results in STAPLE simulations by using identity matrix
        # Set "staple_infinite_swap": true in config to re-enable infinite swap
        self.staple_infinite_swap = config.get("simulation", {}).get("staple_infinite_swap", False)

        # Optional: exclude specific ensembles from infinite-swap even when
        # `staple_infinite_swap` is enabled. Provide a list of ensemble indices
        # (e.g. `[1]` to disable infinite-swap for ensemble `0+`).
        ex_val = config.get("simulation", {}).get("staple_infinite_swap_exclude", [])
        if isinstance(ex_val, int):
            ex_val = [ex_val]
        try:
            self.staple_infinite_swap_exclude = set(int(x) for x in ex_val)
        except Exception:
            # fall back to empty set on bad config
            self.staple_infinite_swap_exclude = set()

        # Fraction of the picks that attempt a PPTIS-like nearest neighbour
        # swap between two TIS ensembles instead of a shooting move. This is
        # only used when infinite swap is disabled; with infinite swap on,
        # the permanent calculation already exchanges paths. Set
        # "staple_swap_frac": 0.0 in the simulation config to only shoot.
        self.staple_swap_frac = float(
            config.get("simulation", {}).get(
                "staple_swap_frac", self.zeroswap
            )
        )

    @property
    def prob(self):
        """Calculate the P matrix for STAPLE.
        
        By default, STAPLE simulations disable infinite swap (similar to REPPTIS)
        to prevent weird results. This returns an identity matrix where each path
        stays in its own ensemble (100% probability) with zero for the ghost ensemble.
        
        To re-enable infinite swap (full permanent calculation), set 
        "staple_infinite_swap": true in the simulation config.
        """
        if not self.staple_infinite_swap:
            # Disable infinite swap: return identity matrix like repex_pp
            if self._last_prob is None:
                logger.info("STAPLE: Infinite swap DISABLED - using identity matrix (no path swaps)")
            prop = np.identity(self.n)
            prop[-1, -1] = 0.  # Zero probability for ghost ensemble
            self._last_prob = prop.copy()
            return prop * (1 - np.array(self._locks))
        else:
            # Use full infinite swap calculation from base REPEX class
            if self._last_prob is None:
                logger.info("STAPLE: Infinite swap ENABLED - using full permanent calculation")

                # Prepare a modified state matrix where excluded ensembles are
                # isolated (zeroed row and column). This makes `inf_retis`
                # compute the permanent as if those ensembles were standalone
                # blocks without mutating `self._locks`.
                state_for_inf = abs(self.state).copy()
                valid_excludes = []
                if getattr(self, 'staple_infinite_swap_exclude', None):
                    for ex in sorted(self.staple_infinite_swap_exclude):
                        # reject ghost ensemble exclusion (last index) and invalid indices
                        if ex == self.n - 1:
                            logger.warning(
                                f"Ignoring staple_infinite_swap_exclude entry {ex}: cannot exclude ghost ensemble"
                            )
                            continue
                        if 0 <= ex < state_for_inf.shape[0]:
                            # zero out row and column so inf_retis treats this
                            # ensemble as an isolated 1x1 block
                            state_for_inf[ex, :] = 0.0
                            state_for_inf[:, ex] = 0.0
                            state_for_inf[ex, ex] = 1.0  # Ensure diagonal is 1.0 for isolated ensemble
                            valid_excludes.append(ex)
                        else:
                            logger.warning(
                                f"staple_infinite_swap_exclude contains invalid ensemble index {ex}"
                            )

                # Run permanent calculation using the modified state matrix
                prob = self.inf_retis(state_for_inf, self._locks)

                # Log excluded ensembles (probability row should already be identity)
                for ex in valid_excludes:
                    logger.info(
                        f"STAPLE: Infinite swap excluded for ensemble {ex} (isolated in state for inf_retis)"
                    )

                self._last_prob = prob.copy()
            return self._last_prob

    def find_blocks(self, arr):
        """
        Find blocks in a W matrix using union-find (disjoint-set).

        Avoids both the O(n²) dense boolean allocation of the original
        implementation and the scipy sparse overhead (which dominated for
        the small matrices that REPEX typically uses, n ~ 5-20).
        O(nnz · alpha(n)) time, O(n) memory.
        """
        if arr.shape[0] != arr.shape[1]:
            raise ValueError("Input matrix must be square.")

        n = arr.shape[0]
        if n == 0:
            return []

        # --- union-find with path compression ---
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]  # path halving
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        # Connect nodes for every non-zero entry; symmetrize by unioning both ways
        rows, cols = np.nonzero(arr)
        for r, c in zip(rows.tolist(), cols.tolist()):
            union(r, c)

        # Group indices by root
        groups: dict = defaultdict(list)
        for i in range(n):
            groups[find(i)].append(i)

        blocks = [np.array(v, dtype=np.intp) for v in groups.values()]
        blocks.sort(key=lambda b: b[0])
        return blocks

    @profiled
    def inf_retis(self, input_mat, locks):
        """
        Permanent calculator for STAPLE, optimized with robust block detection.
        """
        # 1. Handle locked rows/columns
        bool_locks = locks == 1
        live_indices = np.where(~bool_locks)[0]
        
        if len(live_indices) == 0:
            return np.zeros_like(input_mat, dtype="longdouble")

        # Create a submatrix with only the "live" (unlocked) rows and columns
        live_mat = input_mat[np.ix_(live_indices, live_indices)]

        # 2. Find independent blocks using sparse connectivity (live_mat passed directly;
        #    find_blocks extracts non-zero positions internally — no binary_mat copy needed)
        with global_profiler.profile_operation("inf_retis:find_blocks"):
            blocks = self.find_blocks(live_mat)

        out = np.zeros_like(live_mat, dtype="longdouble")

        # 3. Process each block independently
        for block_indices in blocks:
            sub_matrix = live_mat[np.ix_(block_indices, block_indices)]
            n_block = sub_matrix.shape[0]

            if n_block == 0:
                continue

            # Determine algorithm once; reuse inside the profiled block.
            # Algorithm selection:
            #   trivial   — 1×1 block
            #   quick     — all non-zero rows equal (greedy sweep is exact)
            #   contiguous— STAPLE-structured rows with bandwidth ≤ 10;
            #               uses forward-backward bitmask DP in O(n × 2^w)
            #               where w = max row bandwidth — thousands of times
            #               faster than Glynn for large n.
            #   glynn     — unstructured blocks ≤ 12 (Glynn exact permanent)
            #   random    — everything else (Monte Carlo, 10k steps)
            if n_block == 1:
                algo = "trivial"
            elif np.all(np.isclose(sub_matrix, sub_matrix[0, :]) | (sub_matrix == 0)):
                algo = "quick"
            else:
                # Measure max row bandwidth and check contiguity in one pass
                _bw = 0
                _contiguous = True
                for _row in sub_matrix:
                    _nz = np.flatnonzero(_row)
                    if len(_nz) == 0:
                        continue
                    _span = int(_nz[-1]) - int(_nz[0]) + 1
                    if _span != len(_nz):  # gap → not contiguous
                        _contiguous = False
                        break
                    if _span > _bw:
                        _bw = _span
                if _contiguous and _bw <= 10:
                    algo = "contiguous"
                elif n_block <= 12:
                    algo = "glynn"
                else:
                    algo = "random"

            # Use algo-specific operation name so the profiler report shows
            # per-algorithm breakdowns (e.g. "inf_retis:block:quick").
            with global_profiler.profile_operation(f"inf_retis:block:{algo}", additional_data={"size": n_block}):
                if algo == "trivial":
                    prob_matrix = np.array([[1.0]])
                elif algo == "quick":
                    prob_matrix = self.quick_prob(sub_matrix)
                elif algo == "contiguous":
                    prob_matrix = self._contiguous_permanent_prob(sub_matrix)
                elif algo == "glynn":
                    prob_matrix = self.permanent_prob(sub_matrix)
                else:
                    self._random_count += 1
                    logger.info(f"Using random method for block of size {n_block}")
                    prob_matrix = self.random_prob(sub_matrix)

            # Place the calculated probability matrix into the correct block of the output matrix
            out[np.ix_(block_indices, block_indices)] = prob_matrix

        # 4. Normalize and verify the probability matrix
        row_sums = np.sum(out, axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0  # Avoid division by zero for empty rows
        if np.any(row_sums > 0):
            # if np.any(row_sums > 1):
                # print(f"Warning: Row sums exceed 1: {out}")
            out /= row_sums
        
        # 5. Re-insert rows/columns for locked ensembles
        final_out = np.zeros_like(input_mat, dtype="longdouble")
        final_out[np.ix_(live_indices, live_indices)] = out
        
        return final_out

    @profiled
    def add_traj(self, ens, traj, valid, count=True, n=0):
        """Add traj to state and calculate P matrix.

        When infinite swap is disabled, behaves like REPPTIS where each path
        stays in its own ensemble with 100% probability.
        """
        if not self.staple_infinite_swap:
            # Disable infinite swap: use REPPTIS-style behavior
            valid = np.zeros(self.n)
            valid[ens + self._offset] = 1.
            ens += self._offset
            assert valid[ens] != 0
            # invalidate last prob
            self._last_prob = None
            self._trajs[ens] = traj
            self.state[ens, :] = valid
            self.unlock(ens)
            # Calculate P matrix (will return identity matrix)
            self.prob
        else:
            # Use full infinite swap behavior from base class
            super().add_traj(ens, traj, valid, count, n)

    def pick(self):
        """Pick path and ens.

        With infinite swap enabled the base REPEX behaviour is kept: the
        permanent already exchanges paths over all ensembles, so only the
        `[0^-] <-> [0^+]` swap is proposed on top of it.

        With infinite swap disabled the P matrix is the identity, so every
        path stays in its own ensemble and paths would never be exchanged
        at all. To still sample exchanges, a fraction `staple_swap_frac`
        of the picks proposes a PPTIS-like swap with a randomly chosen
        neighbouring ensemble, which is carried out by
        `infretis.core.tis.staple_swap`.
        """
        if self.staple_infinite_swap:
            return super().pick()

        prob = self.prob.astype("float64").flatten()
        p = self.rgen.choice(self.n**2, p=np.nan_to_num(prob / np.sum(prob)))
        traj, ens = np.divmod(p, self.n)
        self.swap(traj, ens)
        self.lock(ens)
        traj = self._trajs[ens]

        ens_nums = (ens - self._offset,)
        inp_trajs = (traj,)

        if (
            (ens == self._offset and not self._locks[self._offset - 1])
            or (ens == self._offset - 1 and not self._locks[self._offset])
        ) and self.rgen.random() < self.zeroswap:
            # `[0^-] <-> [0^+]` swap, exactly as in the base REPEX class.
            if ens == self._offset:
                # ens = 0
                other = self._offset - 1
                other_traj = self.pick_traj_ens(other)
                ens_nums = (-1, 0)
                inp_trajs = (other_traj, traj)
            else:
                # ens = -1
                other = self._offset
                other_traj = self.pick_traj_ens(other)
                ens_nums = (-1, 0)
                inp_trajs = (traj, other_traj)
        elif ens >= self._offset and self.rgen.random() < self.staple_swap_frac:
            # Nearest neighbour swap between two TIS ensembles. The
            # direction is drawn symmetrically and nothing is swapped when
            # it points outside of the ensemble range, so that both
            # ensembles of a pair propose the pair equally often.
            neighb = int(ens) + int(self.rgen.choice([-1, 1]))
            if self._offset <= neighb <= self.n - 2 and not self._locks[neighb]:
                other_traj = self.pick_traj_ens(neighb)
                pair = sorted(
                    ((int(ens), traj), (neighb, other_traj)),
                    key=lambda item: item[0],
                )
                ens_nums = tuple(e - self._offset for e, _ in pair)
                inp_trajs = tuple(t for _, t in pair)
                logger.info(
                    "Proposing staple swap between %s and %s",
                    ens_nums[0] + 1,
                    ens_nums[1] + 1,
                )

        # lock and print the picked traj and ens
        pat_nums = [str(i.path_number) for i in inp_trajs]
        self.locked.append((list(ens_nums), pat_nums))
        if self.printing():
            self.print_pick(ens_nums, pat_nums, self.cworker)
        picked = {}

        child_rng = spawn_rng(self.rgen)
        for ens_num, inp_traj in zip(ens_nums, inp_trajs):
            ens_pick = self.ensembles[ens_num + 1]
            ens_pick["rgen"] = spawn_rng(child_rng)
            picked[ens_num] = {
                "ens": ens_pick,
                "traj": inp_traj,
                "pn_old": inp_traj.path_number,
            }
        return picked

    @profiled
    def permanent_prob(self, arr):
        """P matrix calculation for specific W matrix."""
        out = np.zeros(shape=arr.shape, dtype="longdouble")
        # Don't overwrite input arr
        scaled_arr = arr.copy()
        n = len(scaled_arr)
        # Rescaling the W-matrix avoids numerical instabilities when the
        # matrix is large and contains large weights from
        # high-acceptance moves
        if n > 0:
            row_max = np.max(scaled_arr, axis=1, keepdims=True)
            row_max[row_max == 0] = 1.0
            scaled_arr = scaled_arr / row_max

        for i in range(n):
            rows = [r for r in range(n) if r != i]
            sub_arr = scaled_arr[rows, :]
            for j in range(n):
                if scaled_arr[i][j] == 0:
                    continue
                columns = [r for r in range(n) if r != j]
                M = sub_arr[:, columns]
                f = self.fast_glynn_perm(M)
                out[i][j] = f * scaled_arr[i][j]
        
        # Use the same normalization as base REPEX
        row_sums = np.sum(out, axis=1)
        max_row_sum = max(row_sums) if len(row_sums) > 0 else 1.0
        if max_row_sum > 0:
            return out / max_row_sum
        return out

    @profiled
    def quick_prob(self, arr):
        """Optimized quick P matrix calculation leveraging STAPLE's contiguous row structure."""
        # STAPLE property: each row has exactly one contiguous subsequence of non-zeros
        # This allows for much more efficient permanent calculation
        
        # Convert to working matrix (0/1) to analyze structure
        working_mat = np.where(arr != 0, 1, 0)
        n = arr.shape[0]
        
        # Check if all rows are identical (simple uniform case)
        first_row = working_mat[0]
        if np.all(np.all(working_mat == first_row, axis=1)):
            # All rows are identical - create uniform distribution
            out_mat = working_mat.astype("longdouble")
            # Normalize each row to sum to 1
            row_sums = out_mat.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1  # Avoid division by zero
            out_mat = out_mat / row_sums
            return out_mat

        # For small matrices (< 5x5), optimization overhead isn't worth it
        if n < 5:
            return self.permanent_prob(arr)

        # For STAPLE matrices, check if we can use contiguous structure optimization,
        # but only if the row bandwidth is small enough for the bitmask DP to be fast.
        # A bandwidth > 10 → 2^bw states per DP layer → prohibitively slow in Python.
        if self._is_staple_structured(working_mat):
            bw = 0
            for row in working_mat:
                nz = np.flatnonzero(row)
                if len(nz):
                    bw = max(bw, int(nz[-1]) - int(nz[0]) + 1)
            if bw <= 10:
                return self._contiguous_permanent_prob(arr)
            # Large bandwidth — fall through to random approximation below.
        
        if n <= 12:
            return self.permanent_prob(arr)
        # Large unstructured block: use MC approximation (same as "random" algo path)
        return self.random_prob(arr)

    def _is_staple_structured(self, working_mat):
        """Check if matrix has STAPLE structure: contiguous non-zero subsequences in each row."""
        n = working_mat.shape[0]
        
        for i in range(n):
            row = working_mat[i]
            # Find the first and last non-zero indices
            nonzero_indices = np.where(row != 0)[0]
            
            if len(nonzero_indices) == 0:
                continue  # Empty row is valid
            
            # Check if all elements between first and last non-zero are also non-zero
            first_nonzero = nonzero_indices[0] 
            last_nonzero = nonzero_indices[-1]
            
            # All elements in range [first_nonzero, last_nonzero] should be non-zero
            for j in range(first_nonzero, last_nonzero + 1):
                if row[j] == 0:
                    return False  # Found a "hole" - not STAPLE structured
        
        return True
    
    def _contiguous_permanent_prob(self, arr):
        """P matrix via forward-backward bitmask DP for contiguous-row matrices.

        For a matrix where every row's non-zeros form a contiguous span of width
        at most w, this runs in O(n × 2^w) — thousands of times faster than
        Glynn's O(n × 2^n) for large n with small bandwidth (typical STAPLE
        staircase matrices have w ~ 3-4).

        Algorithm:
          fwd[i][S] = Σ_{σ: rows 0..i-1 → cols S} Π a[k,σ(k)]
          bwd[i][S] = Σ_{σ: rows i..n-1 → cols S} Π a[k,σ(k)]
          P[i,j]    = a[i,j] × Σ_{Sf ∈ fwd[i], j∉Sf} fwd[i][Sf] · bwd[i+1][full∖Sf∖{j}]
        """
        n = arr.shape[0]
        out = np.zeros((n, n), dtype=np.longdouble)
        if n == 0:
            return out

        # Scale to avoid numerical instability
        scaled = arr.astype(np.longdouble).copy()
        row_max = np.max(scaled, axis=1, keepdims=True)
        row_max[row_max == 0] = 1.0
        scaled /= row_max

        # Non-zero column ranges [l[i], r[i]] for each row
        l = np.empty(n, dtype=np.intp)
        r = np.empty(n, dtype=np.intp)
        for i in range(n):
            nz = np.flatnonzero(scaled[i])
            if len(nz) == 0:
                return out  # zero row → permanent is 0
            l[i] = int(nz[0])
            r[i] = int(nz[-1])

        # Forward DP
        fwd = [dict() for _ in range(n + 1)]
        fwd[0][0] = np.longdouble(1.0)
        for i in range(n):
            cur, nxt = fwd[i], fwd[i + 1]
            for S, val in cur.items():
                for j in range(l[i], r[i] + 1):
                    v = scaled[i, j]
                    if v == 0:
                        continue
                    bit_j = 1 << j
                    if S & bit_j:
                        continue
                    key = S | bit_j
                    if key in nxt:
                        nxt[key] += val * v
                    else:
                        nxt[key] = val * v

        # Backward DP
        bwd = [dict() for _ in range(n + 1)]
        bwd[n][0] = np.longdouble(1.0)
        for i in range(n - 1, -1, -1):
            cur, prv = bwd[i + 1], bwd[i]
            for S, val in cur.items():
                for j in range(l[i], r[i] + 1):
                    v = scaled[i, j]
                    if v == 0:
                        continue
                    bit_j = 1 << j
                    if S & bit_j:
                        continue
                    key = S | bit_j
                    if key in prv:
                        prv[key] += val * v
                    else:
                        prv[key] = val * v

        full_mask = (1 << n) - 1

        # Assemble P[i,j] from forward and backward contributions
        for i in range(n):
            fwd_i = fwd[i]
            bwd_ip1 = bwd[i + 1]
            for j in range(l[i], r[i] + 1):
                v_ij = scaled[i, j]
                if v_ij == 0:
                    continue
                bit_j = 1 << j
                contrib = np.longdouble(0.0)
                for S_f, v_f in fwd_i.items():
                    if S_f & bit_j:
                        continue
                    v_b = bwd_ip1.get(full_mask ^ S_f ^ bit_j)
                    if v_b:
                        contrib += v_f * v_b
                out[i, j] = v_ij * contrib

        # Normalize
        row_sums = np.sum(out, axis=1)
        max_rs = float(np.max(row_sums)) if np.any(row_sums > 0) else 1.0
        if max_rs > 0:
            out /= max_rs
        return out
    
    def _fast_contiguous_permanent(self, matrix):
        """Fast permanent calculation leveraging contiguous structure."""
        n = matrix.shape[0]
        
        if n <= 2:
            # For small matrices, use direct calculation
            return self.fast_glynn_perm(matrix)
        
        # For larger matrices with contiguous structure, we can potentially
        # decompose the permanent calculation more efficiently
        
        # Check if matrix has a special structure we can exploit
        working_mat = np.where(matrix != 0, 1, 0)
        
        # If it's upper triangular (common in STAPLE), permanent = product of diagonal
        if self._is_upper_triangular(working_mat):
            return np.prod(np.diag(matrix))
        
        # If it's block diagonal, we can compute permanent as product of block permanents
        blocks = self._find_diagonal_blocks(working_mat)
        if len(blocks) > 1:
            total_perm = 1.0
            for block_indices in blocks:
                if len(block_indices) == 1:
                    total_perm *= matrix[block_indices[0], block_indices[0]]
                else:
                    block_matrix = matrix[np.ix_(block_indices, block_indices)]
                    total_perm *= self.fast_glynn_perm(block_matrix)
            return total_perm
        
        # For other contiguous structures, fall back to Glynn's algorithm
        # but the contiguous structure might still provide numerical advantages
        return self.fast_glynn_perm(matrix)
    
    def _is_upper_triangular(self, working_mat):
        """Check if a 0/1 matrix is upper triangular."""
        n = working_mat.shape[0]
        for i in range(n):
            for j in range(i):
                if working_mat[i, j] != 0:
                    return False
        return True
    
    def _find_diagonal_blocks(self, working_mat):
        """Find diagonal blocks in a matrix."""
        n = working_mat.shape[0]
        visited = np.zeros(n, dtype=bool)
        blocks = []
        
        for i in range(n):
            if visited[i]:
                continue
            
            # Find connected component starting from i
            block = []
            stack = [i]
            
            while stack:
                current = stack.pop()
                if visited[current]:
                    continue
                    
                visited[current] = True
                block.append(current)
                
                # Add connected nodes (non-zero elements)
                for j in range(n):
                    if not visited[j] and (working_mat[current, j] != 0 or working_mat[j, current] != 0):
                        stack.append(j)
            
            if block:
                blocks.append(sorted(block))
        
        return blocks

    def enumerated_prob(self, arr, enforce_diag=False):
        """Exact P matrix via enumeration for small blocks.

        If enforce_diag is True, only permutations p with both
        arr[i, p[i]] != 0 and arr[p[i], i] != 0 for all i are allowed.
        """
        n = arr.shape[0]
        P = np.zeros_like(arr, dtype="longdouble")
        if n == 0:
            return P

        perms = itertools.permutations(range(n))
        valid = []
        for p in perms:
            if all(arr[i, p[i]] != 0 for i in range(n)):    # diagonal-nonzero + row->ensemble validity
                valid.append(p)
            # ok_forward = True
            # ok_diag = True
            # for i, j in enumerate(p):
                # if arr[i, j] == 0:
                #     ok_forward = False      # 
                #     break   
                # if enforce_diag and arr[j, i] == 0:
                #     ok_diag = False
                #     break
            # if ok_forward and (not enforce_diag or ok_diag):
            #     valid.append(p)

        Z = len(valid)
        if Z == 0:
            # No valid permutations - return zero matrix (caller must handle)
            return P

        for p in valid:
            for i, j in enumerate(p):
                P[i, j] += 1.0 / Z

        return P

    @profiled
    def _valid_start(self, arr):
        """Row of `arr` that sits in each column of a permutation every path is valid in (the diagonal where it
        is valid, else a maximum matching); None where no such permutation exists."""
        size = len(arr)
        if np.all(np.diag(arr) > 0):
            return np.arange(size)
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment((np.asarray(arr) <= 0).astype(float))
        if np.any(np.asarray(arr)[rows, cols] <= 0):
            return None
        start = np.empty(size, dtype=int)
        start[cols] = rows
        return start

    def random_prob(self, arr, n=10_000):
        """P matrix calculation for specific W matrix.

        The Markov chain over permutations starts from a permutation every path is valid in. That is the identity
        only while each path is valid in the ensemble it sits in; after `swap` has put a displaced path into an
        ensemble it is not valid in (the block is then not on its diagonal), the identity start returned
        probability mass on invalid pairs and the next pick gave a path to an ensemble it cannot be in (OAH-G5
        pass 3, 2026-12-14: path 2, valid in ensembles 1-6, shot in ensemble 10). Where no valid permutation
        exists the old identity start is kept."""
        size = len(arr)
        perm0 = self._valid_start(arr)
        if perm0 is None:
            perm0 = np.arange(size)
        current_state = np.zeros((size, size))
        current_state[perm0, np.arange(size)] = 1.0
        out = current_state.astype("longdouble")
        choices = len(arr) // 2
        even = choices * 2 == len(arr)

        # Zero weights (path not valid in an ensemble) are expected here;
        # the resulting nan/inf are handled by nan_to_num, so silence the
        # divide warnings.
        with np.errstate(divide="ignore", invalid="ignore"):
            # The probability to go right
            prob_right = np.nan_to_num(np.roll(arr, -1, axis=1) / arr)

            # The probability to go left
            prob_left = np.nan_to_num(np.roll(arr, 1, axis=1) / arr)

        start = 0
        zero_one = np.array([0, 1])
        p_m = np.array([1, -1])
        temp = (perm0.copy(), np.arange(size))              # (row, column) of the ones, in column order

        for i in range(n):
            direction = self.rgen.choice(p_m)
            if not even:
                start = self.rgen.choice(zero_one)

            temp_left = prob_left[temp]
            temp_right = prob_right[temp]

            if not even:
                start = self.rgen.choice(zero_one)

            if direction == -1:
                probs = (
                    temp_left[start:-1:2]
                    * np.roll(temp_right, 1, axis=0)[start:-1:2]
                )
            else:
                probs = temp_right[start:-1:2] * temp_left[start + 1 :: 2]

            r_nums = self.rgen.random(choices)
            success = r_nums < probs

            for j in np.where(success)[0]:
                idx = j * 2 + start
                temp_state = current_state[:, [idx + direction, idx]]
                current_state[:, [idx, idx + direction]] = temp_state
                temp_state_2 = temp[0][[idx + direction, idx]]
                temp[0][[idx, idx + direction]] = temp_state_2

            out += current_state

        return out / (n + 1)

    def print_shooted(self, md_items, pn_news):
        """Print shooted."""
        moves = md_items["moves"]
        ens_nums = " ".join([f"00{i+1}" for i in md_items["ens_nums"]])
        pnum_old = " ".join([str(i) for i in md_items["pnum_old"]])
        pnum_new = " ".join([str(i) for i in pn_news])
        trial_lens = " ".join([str(i) for i in md_items["trial_len"]])
        trial_ops = " ".join(
            [f"[{i[0]:4.4f} {i[1]:4.4f}]" for i in md_items["trial_op"]]
        )
        status = md_items["status"]
        simtime = md_items["md_end"] - md_items["md_start"]
        logger.info(
            f"shooted {' '.join(moves)} in ensembles: {ens_nums}"
            f" with paths: {pnum_old} -> {pnum_new}"
        )
        logger.info(
            "with status:"
            f" {status} len: {trial_lens} op: {trial_ops} and"
            f" worker: {self.cworker} total time: {simtime:.2f}"
        )
        self.print_state()

    def print_start(self):
        """Print start."""
        logger.info("stored ensemble paths:")
        ens_num = self.live_paths()
        logger.info(
            " ".join([f"00{i}: {j}," for i, j in enumerate(ens_num)]) + "\n"
        )
        self.print_state()

    def plot_path_validation(self, traj, traj_data, ens_num, move_type="sh"):
        """Plot path with validation info for visual debugging."""
        try:
            # Get trajectory order parameter values
            try:
                orders = traj.get_orders_array()
            except:
                orders = np.array([php.order[0] for php in traj.phasepoints])
 
            # Create figure with high DPI for clarity
            fig, ax = plt.subplots(figsize=(12, 8), dpi=100)
            
            # Plot the path
            ax.plot(range(len(orders)), orders, 'b-', linewidth=2, label='Path trajectory')
            ax.scatter(range(len(orders)), orders, c='blue', s=20, alpha=0.6)
            
            # Plot interfaces
            interfaces = self.interfaces
            for i, interface in enumerate(interfaces):
                color = 'red' if i == 0 else 'orange' if i == len(interfaces)-1 else 'gray'
                linestyle = '--' if i in [0, len(interfaces)-1] else ':'
                ax.axhline(y=interface, color=color, linestyle=linestyle, alpha=0.7, 
                          label=f'Interface {i}: {interface:.3f}')
            
            # Highlight shooting region if it exists for this specific ensemble
            if ('sh_region' in traj_data and traj_data['sh_region'] is not None and 
                isinstance(traj_data['sh_region'], dict)):
                
                sh_regions = list(traj_data['sh_region'].items())
                sh_start, sh_end = sh_regions[0][1]
                if sh_start < len(orders) and sh_end < len(orders) and sh_start < sh_end:
                    # Get the order parameter range in the shooting region
                    sh_orders = orders[sh_start:sh_end+1]
                    if len(sh_orders) > 0:
                        sh_op_min = np.min(sh_orders)
                        sh_op_max = np.max(sh_orders)
                        
                        # Create horizontal bands showing the shooting region's OP range
                        ax.axhspan(sh_op_min, sh_op_max, alpha=0.2, color='green', 
                                  label=f'Shooting region OP range [{sh_op_min:.3f}, {sh_op_max:.3f}]')
                        
                        # Highlight the path segment in the shooting region
                        sh_x = range(sh_start, min(sh_end+1, len(orders)))
                        sh_y = orders[sh_start:min(sh_end+1, len(orders))]
                        ax.plot(sh_x, sh_y, 'g-', linewidth=4, alpha=0.7, 
                               label=f'Shooting region path (ens {ens_num}) [{sh_start}-{sh_end}]')
                        ax.scatter(sh_x, sh_y, c='darkgreen', s=30, alpha=0.8, zorder=4)
                        
                        # Mark shooting region boundaries on x-axis
                        ax.axvline(x=sh_start, color='green', linestyle='--', alpha=0.8, linewidth=2)
                        ax.axvline(x=sh_end, color='green', linestyle='--', alpha=0.8, linewidth=2)
                        
                        # Add text annotations for shooting region boundaries
                        ax.annotate(f'Shooting start\n(step {sh_start})', 
                                   xy=(sh_start, sh_orders[0]), xytext=(sh_start-10, sh_orders[0]+0.1),
                                   arrowprops=dict(arrowstyle='->', color='green', alpha=0.7),
                                   fontsize=10, color='darkgreen', ha='center')
                        ax.annotate(f'Shooting end\n(step {sh_end})', 
                                   xy=(sh_end, sh_orders[-1]), xytext=(sh_end+10, sh_orders[-1]+0.1),
                                   arrowprops=dict(arrowstyle='->', color='green', alpha=0.7),
                                   fontsize=10, color='darkgreen', ha='center')
            
            # Mark trajectory extremes
            if hasattr(traj, 'ordermax') and hasattr(traj, 'ordermin'):
                max_idx = np.argmax(orders)
                min_idx = np.argmin(orders)
                ax.scatter(max_idx, orders[max_idx], c='red', s=100, marker='^', 
                          label=f'Max OP: {traj.ordermax[0]:.3f}', zorder=5)
                ax.scatter(min_idx, orders[min_idx], c='purple', s=100, marker='v',
                          label=f'Min OP: {traj.ordermin[0]:.3f}', zorder=5)

            # Set labels and title
            ax.set_xlabel('Time step', fontsize=12)
            ax.set_ylabel('Order parameter', fontsize=12)
            
            # Create detailed title with path information
            title_parts = [
                f"Path Validation - {move_type.upper()} move",
                f"Path #{traj.path_number}" if hasattr(traj, 'path_number') else "New path",
                f"Ensemble {ens_num}",
                f"Length: {traj_data.get('length', len(orders))}",
                f"Type: {traj_data.get('ptype', 'Unknown')}"
            ]
            ax.set_title('\n'.join(title_parts), fontsize=14, pad=20)
            
            # Add grid for better readability
            ax.grid(True, alpha=0.3)
            
            # Add legend
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
            
            # Adjust layout to prevent legend cutoff
            plt.tight_layout()
            
            # Add text box with detailed information
            info_text = self._format_traj_info(traj_data, ens_num)
            ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            plt.show(block=True)  # Block execution until plot is closed
            
        except Exception as e:
            logger.warning(f"Failed to plot path validation: {e}")
            print(f"Plot error: {e}")

    def _format_traj_info(self, traj_data, ens_num):
        """Format trajectory information for display."""
        info_lines = [
            f"TRAJECTORY INFO:",
            f"Original Ensemble: {ens_num}",
            f"Path Type: {traj_data.get('ptype', 'Unknown')}",
            f"Length: {traj_data.get('length', 'Unknown')}",
            f"Max OP: {traj_data.get('max_op', 'Unknown'):.4f}" if isinstance(traj_data.get('max_op'), (int, float)) else f"Max OP: {traj_data.get('max_op', 'Unknown')}",
            f"Min OP: {traj_data.get('min_op', 'Unknown'):.4f}" if isinstance(traj_data.get('min_op'), (int, float)) else f"Min OP: {traj_data.get('min_op', 'Unknown')}",
        ]
        
        if ('sh_region' in traj_data and traj_data['sh_region'] is not None and
            isinstance(traj_data['sh_region'], dict)):
            # Display shooting region for the specific ensemble
            if ens_num in traj_data['sh_region']:
                info_lines.append(f"Shooting Region (ens {ens_num}): {traj_data['sh_region'][ens_num]}")
            else:
                info_lines.append(f"Shooting Region: No data for ensemble {ens_num}")
                info_lines.append(f"Available ensembles: {list(traj_data['sh_region'].keys())}")
        
        return '\n'.join(info_lines)

    def plot_path_comparison(self, old_path, new_path, ens_num, old_ptype=None, new_ptype=None, 
                           old_sh_region=None, new_sh_region=None):
        """Compare old and new path properties with side-by-side visualization."""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            # Get order parameter arrays
            try:
                old_orders = old_path.get_orders_array()
            except:
                old_orders = np.array([php.order[0] for php in old_path.phasepoints])
            
            try:
                new_orders = new_path.get_orders_array()
            except:
                new_orders = np.array([php.order[0] for php in new_path.phasepoints])
            
            # Create side-by-side comparison plot
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8), dpi=100)
            
            # Plot old path
            ax1.plot(range(len(old_orders)), old_orders, 'b-', linewidth=2, label='Original path')
            ax1.scatter(range(len(old_orders)), old_orders, c='blue', s=20, alpha=0.6)
            
            # Plot new path
            ax2.plot(range(len(new_orders)), new_orders, 'r-', linewidth=2, label='New path')
            ax2.scatter(range(len(new_orders)), new_orders, c='red', s=20, alpha=0.6)
            
            # Add interfaces to both plots
            interfaces = self.interfaces
            for ax in [ax1, ax2]:
                for i, interface in enumerate(interfaces):
                    color = 'red' if i == 0 else 'orange' if i == len(interfaces)-1 else 'gray'
                    linestyle = '--' if i in [0, len(interfaces)-1] else ':'
                    ax.axhline(y=interface, color=color, linestyle=linestyle, alpha=0.7, 
                              label=f'Interface {i}: {interface:.3f}')
            
            # Highlight old shooting region
            if old_sh_region is not None and isinstance(old_sh_region, (tuple, list)) and len(old_sh_region) == 2:
                sh_start, sh_end = old_sh_region
                if sh_start < len(old_orders) and sh_end < len(old_orders) and sh_start < sh_end:
                    sh_orders = old_orders[sh_start:sh_end+1]
                    if len(sh_orders) > 0:
                        sh_x = range(sh_start, min(sh_end+1, len(old_orders)))
                        sh_y = old_orders[sh_start:min(sh_end+1, len(old_orders))]
                        ax1.plot(sh_x, sh_y, 'g-', linewidth=4, alpha=0.7, 
                               label=f'Old shooting region [{sh_start}-{sh_end}]')
                        ax1.axvline(x=sh_start, color='green', linestyle='--', alpha=0.8, linewidth=2)
                        ax1.axvline(x=sh_end, color='green', linestyle='--', alpha=0.8, linewidth=2)
            
            # Highlight new shooting region
            if new_sh_region is not None and isinstance(new_sh_region, (tuple, list)) and len(new_sh_region) == 2:
                sh_start, sh_end = new_sh_region
                if sh_start < len(new_orders) and sh_end < len(new_orders) and sh_start < sh_end:
                    sh_orders = new_orders[sh_start:sh_end+1]
                    if len(sh_orders) > 0:
                        sh_x = range(sh_start, min(sh_end+1, len(new_orders)))
                        sh_y = new_orders[sh_start:min(sh_end+1, len(new_orders))]
                        ax2.plot(sh_x, sh_y, 'g-', linewidth=4, alpha=0.7, 
                               label=f'New shooting region [{sh_start}-{sh_end}]')
                        ax2.axvline(x=sh_start, color='green', linestyle='--', alpha=0.8, linewidth=2)
                        ax2.axvline(x=sh_end, color='green', linestyle='--', alpha=0.8, linewidth=2)
            
            # Set titles and labels
            ax1.set_title(f'BEFORE Shooting Move\nEnsemble {ens_num}\nType: {old_ptype or "Unknown"}\nLength: {len(old_orders)}', 
                         fontsize=12, pad=15)
            ax2.set_title(f'AFTER Shooting Move\nEnsemble {ens_num}\nType: {new_ptype or "Unknown"}\nLength: {len(new_orders)}', 
                         fontsize=12, pad=15)
            
            for ax in [ax1, ax2]:
                ax.set_xlabel('Time step', fontsize=11)
                ax.set_ylabel('Order parameter', fontsize=11)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=9, loc='upper right')
            
            # Add overall title
            fig.suptitle(f'🎯 STAPLE PATH COMPARISON - Ensemble {ens_num} 🎯', 
                        fontsize=16, fontweight='bold')
            
            plt.tight_layout()
            plt.show(block=True)  # Block execution until plot is closed
            
        except Exception as e:
            logger.warning(f"Failed to plot path comparison: {e}")
            print(f"Plot comparison error: {e}")

    def plot_sh_region_comparison(self, path, ens_num, original_sh_region=None, 
                                 current_sh_region=None, was_calculated=False):
        """Plot comparison of sh_regions on the same trajectory."""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            # Get order parameter array
            try:
                orders = path.get_orders_array()
            except:
                orders = np.array([php.order[0] for php in path.phasepoints])
            
            # Create figure
            fig, ax = plt.subplots(figsize=(14, 8), dpi=100)
            
            # Plot the path
            ax.plot(range(len(orders)), orders, 'b-', linewidth=2, label='Path trajectory', alpha=0.7)
            ax.scatter(range(len(orders)), orders, c='blue', s=15, alpha=0.5)
            
            # Add interfaces
            interfaces = self.interfaces
            for i, interface in enumerate(interfaces):
                color = 'red' if i == 0 else 'orange' if i == len(interfaces)-1 else 'gray'
                linestyle = '--' if i in [0, len(interfaces)-1] else ':'
                ax.axhline(y=interface, color=color, linestyle=linestyle, alpha=0.7, 
                          label=f'Interface {i}: {interface:.3f}')
            
            # Plot original sh_region (if it existed)
            if original_sh_region is not None and isinstance(original_sh_region, (tuple, list)) and len(original_sh_region) == 2:
                sh_start, sh_end = original_sh_region
                if sh_start < len(orders) and sh_end < len(orders) and sh_start <= sh_end:
                    # Highlight the original shooting region
                    sh_x = range(sh_start, min(sh_end+1, len(orders)))
                    sh_y = orders[sh_start:min(sh_end+1, len(orders))]
                    ax.plot(sh_x, sh_y, 'purple', linewidth=6, alpha=0.8, 
                           label=f'ORIGINAL sh_region [{sh_start}-{sh_end}]')
                    
                    # Mark boundaries with vertical lines
                    ax.axvline(x=sh_start, color='purple', linestyle='--', alpha=0.9, linewidth=3)
                    ax.axvline(x=sh_end, color='purple', linestyle='--', alpha=0.9, linewidth=3)
                    
                    # Add text annotations
                    mid_point = (sh_start + sh_end) // 2
                    if mid_point < len(orders):
                        ax.annotate(f'ORIGINAL\n[{sh_start}-{sh_end}]', 
                                   xy=(mid_point, orders[mid_point]), 
                                   xytext=(mid_point, orders[mid_point] + 0.2),
                                   arrowprops=dict(arrowstyle='->', color='purple', alpha=0.8),
                                   fontsize=10, color='purple', ha='center', fontweight='bold')
            
            # Plot current sh_region (after get_sh_region call or unchanged)
            if current_sh_region is not None and isinstance(current_sh_region, (tuple, list)) and len(current_sh_region) == 2:
                sh_start, sh_end = current_sh_region
                if sh_start < len(orders) and sh_end < len(orders) and sh_start <= sh_end:
                    # Only plot if different from original OR if it was calculated
                    if original_sh_region != current_sh_region or was_calculated:
                        # Highlight the current shooting region
                        sh_x = range(sh_start, min(sh_end+1, len(orders)))
                        sh_y = orders[sh_start:min(sh_end+1, len(orders))]
                        color = 'green' if was_calculated else 'orange'
                        label_suffix = ' (CALCULATED)' if was_calculated else ' (UNCHANGED)'
                        ax.plot(sh_x, sh_y, color, linewidth=4, alpha=0.7, 
                               label=f'CURRENT sh_region [{sh_start}-{sh_end}]{label_suffix}')
                        
                        # Mark boundaries with vertical lines
                        ax.axvline(x=sh_start, color=color, linestyle=':', alpha=0.8, linewidth=2)
                        ax.axvline(x=sh_end, color=color, linestyle=':', alpha=0.8, linewidth=2)
                        
                        # Add text annotations
                        mid_point = (sh_start + sh_end) // 2
                        if mid_point < len(orders):
                            y_offset = 0.1 if was_calculated else -0.1
                            ax.annotate(f'CURRENT\n[{sh_start}-{sh_end}]', 
                                       xy=(mid_point, orders[mid_point]), 
                                       xytext=(mid_point, orders[mid_point] + y_offset),
                                       arrowprops=dict(arrowstyle='->', color=color, alpha=0.8),
                                       fontsize=10, color=color, ha='center', fontweight='bold')
            
            # Set labels and title
            ax.set_xlabel('Time step', fontsize=12)
            ax.set_ylabel('Order parameter', fontsize=12)
            
            # Create detailed title
            status = "CALCULATED" if was_calculated else "ALREADY EXISTS"
            title_parts = [
                f'🎯 SHOOTING REGION COMPARISON - Ensemble {ens_num}',
                f'Status: sh_region {status}',
                f'Path Length: {len(orders)}'
            ]
            ax.set_title('\n'.join(title_parts), fontsize=14, pad=20, fontweight='bold')
            
            # Add grid and legend
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=10, loc='upper right')
            
            # Add info box
            info_text = f"SHOOTING REGION ANALYSIS:\n"
            if original_sh_region is None:
                info_text += "• ORIGINAL: None (not set before)\n"
            else:
                info_text += f"• ORIGINAL: {original_sh_region}\n"
            
            if current_sh_region is None:
                info_text += "• CURRENT: None"
            else:
                info_text += f"• CURRENT: {current_sh_region}"
                
            if was_calculated:
                info_text += " (NEWLY CALCULATED)"
            else:
                info_text += " (UNCHANGED FROM ORIGINAL)"
            
            ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=11,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
            
            plt.tight_layout()
            plt.show(block=True)  # Block execution until plot is closed
            
        except Exception as e:
            logger.warning(f"Failed to plot sh_region comparison: {e}")
            print(f"Plot sh_region comparison error: {e}")

    def print_traj_data_detailed(self, traj_data, traj_num):
        """Print detailed trajectory data after treat_output."""
        print("\n" + "="*60)
        print(f"TRAJECTORY DATA AFTER TREAT_OUTPUT - Path #{traj_num}")
        print("="*60)
        
        for key, value in traj_data.items():
            if key == 'frac':
                print(f"  {key:>15}: {value} (shape: {value.shape if hasattr(value, 'shape') else 'N/A'})")
            elif key == 'weights':
                if hasattr(value, '__len__') and len(value) > 10:
                    print(f"  {key:>15}: [first 5: {value[:5]}, ..., last 5: {value[-5:]}] (length: {len(value)})")
                else:
                    print(f"  {key:>15}: {value}")
            elif key == 'adress':
                if isinstance(value, list) and len(value) > 3:
                    print(f"  {key:>15}: [showing first 3 of {len(value)} files]")
                    for i, addr in enumerate(value[:3]):
                        print(f"                   [{i}]: {addr}")
                else:
                    print(f"  {key:>15}: {value}")
            else:
                print(f"  {key:>15}: {value}")
        
        print("="*60)

    def print_state(self):
        """Print state."""
        last_prob = True
        if isinstance(self._last_prob, type(None)):
            self.prob
            last_prob = False

        logger.info("===")
        logger.info(" xx |\tv Ensemble numbers v")
        to_print = [f"{i:03.0f}" for i in range(self.n - 1)]
        for i in range(len(to_print[0])):
            to_print0 = " ".join([j[i] for j in to_print])
            if i == len(to_print[0]) - 1:
                to_print0 += "\t\tmax_op\tmin_op\tlen"
            logger.info(" xx |\t" + to_print0)

        logger.info(" -- |\t" + "".join("--" for _ in range(self.n + 14)))

        locks = self.locked_paths()
        oil = False
        for idx, live in enumerate(self.live_paths()):
            if live not in locks:
                to_print = f"p{live:02.0f} |\t"
                if (
                    self.state[idx][:-1][idx] == 0
                    or self._last_prob[idx][:-1][idx] < 0.001
                ):
                    oil = True
                for prob in self._last_prob[idx][:-1]:
                    if prob == 1:
                        marker = "x "
                    elif prob == 0:
                        marker = "- "
                    else:
                        marker = f"{int(round(prob*10,1))} "
                        # change if marker == 10
                        if len(marker) == 3:
                            marker = "9 "
                    to_print += marker
                    
                to_print += f"|\t{self.traj_data[live]['max_op'][0]:5.3f} \t"
                to_print += f"{self.traj_data[live]['min_op'][0]:5.3f} \t"
                to_print += f"{self.traj_data[live]['length']:5.0f}"
                logger.info(to_print)
            else:
                to_print = f"p{live:02.0f} |\t"
                logger.info(
                    to_print + "".join(["- " for j in range(self.n - 1)]) + "|"
                )
        if oil:
            logger.info("olive oil")
            oil = False

        logger.info("===")
        if not last_prob:
            self._last_prob = None

    def print_end(self):
        """Print end."""
        live_trajs = self.live_paths()
        stopping = self.cstep
        logger.info("--------------------------------------------------")
        logger.info(f"live trajs: {live_trajs} after {stopping} cycles")
        logger.info("==================================================")
        logger.info("xxx | 000        001     002     003     004     |")
        logger.info("--------------------------------------------------")
        for key, item in self.traj_data.items():
            values = "\t".join(
                [
                    f"{item0:02.2f}" if item0 != 0.0 else "----"
                    for item0 in item["frac"][:-1]
                ]
            )
            logger.info(f"{key:03.0f} * {values} *")

    @profiled
    def _delete_pn_olds(self):
        """Delete files of queued old paths, keeping at most n - 1 queued.

        STAPLE-specific safety guard: a path that was displaced from one
        ensemble may still be the active trajectory in another (due to
        infinite swaps). Such paths are skipped (not deleted, kept in the
        queue) instead of blocking the queue, so later paths still get
        deleted. The queue is stored in restart.toml.
        """
        live = set(self.live_paths())
        load_dir = self.config["simulation"]["load_dir"]
        for pn_old_del in list(self.pn_olds):
            if len(self.pn_olds) <= self.n - 1:
                break
            if int(pn_old_del) in live:
                continue
            del_dic = self.pn_olds.pop(pn_old_del)
            if self.config["output"]["keep_maxop_trajs"]:
                path_dir = os.path.join(load_dir, pn_old_del)
                # delete trajectory files if low orderp (infinit)
                # and directory is not a symlink
                if del_dic["max_op"][0] < self.maxop and not os.path.islink(
                    path_dir
                ):
                    for adress in del_dic["adress"]:
                        if os.path.isfile(adress):
                            os.remove(adress)
            else:
                # delete trajectory files
                for adress in del_dic["adress"]:
                    if os.path.isfile(adress):
                        os.remove(adress)
            # delete txt files
            if self.config["output"].get("delete_old_all", False):
                for txt in ("order.txt", "traj.txt", "energy.txt"):
                    txt_adress = os.path.join(load_dir, pn_old_del, txt)
                    if os.path.isfile(txt_adress):
                        os.remove(txt_adress)
                os.rmdir(os.path.join(load_dir, pn_old_del, "accepted"))
                os.rmdir(os.path.join(load_dir, pn_old_del))
        self.config["current"]["pn_olds"] = self.pn_olds

    def treat_output(self, md_items):
        """Treat output."""
        pn_news = []
        md_items["md_end"] = time.time()
        picked = md_items["picked"]
        traj_num = self.config["current"]["traj_num"]

        for ens_num in picked.keys():
            with global_profiler.profile_operation("treat_output:ensemble", additional_data={"ens": ens_num}):
                pn_old = picked[ens_num]["pn_old"]
                out_traj = picked[ens_num]["traj"]
                self.ensembles[ens_num + 1] = picked[ens_num]["ens"]
                path_status = md_items["status"]

                # ensure we always have an ens_save_idx (may be missing after restart)
                ens_save_idx = None
                if pn_old in self.traj_data:
                    ens_save_idx = self.traj_data[pn_old].get("ens_save_idx")

                for idx, lock in enumerate(self.locked):
                    if str(pn_old) in lock[1]:
                        self.locked.pop(idx)
                # if path is new: number and save the path:
                is_new = out_traj.path_number is None or path_status == "ACC"
                if is_new:
                    # move to accept:
                    if ens_save_idx is None:
                        # fallback to old entry (should exist unless data corrupted)
                        ens_save_idx = self.traj_data.get(pn_old, {}).get("ens_save_idx")
                    out_traj.path_number = traj_num
                    data = {
                        "path": out_traj,
                        "dir": os.path.join(
                            os.getcwd(), self.config["simulation"]["load_dir"]
                        ),
                        "status": path_status,
                    }
                    with global_profiler.profile_operation("treat_output:pstore_output"):
                        out_traj = self.pstore.output(self.cstep, data)
                    if ens_num <= -1:
                        chk_intf = out_traj.check_interfaces(self.ensembles[ens_num + 1]['interfaces'])
                        self.traj_data[traj_num] = {
                        "frac": np.zeros(self.n, dtype="longdouble"),
                        "max_op": out_traj.ordermax,
                        "min_op": out_traj.ordermin,
                        "length": out_traj.length,
                        "weights": out_traj.weights,
                        "adress": out_traj.adress,
                        "ens_save_idx": ens_save_idx,
                        "ptype": str((chk_intf[0] if chk_intf[0] is not None else "") + chk_intf[2] + (chk_intf[1] if chk_intf[1] is not None else "")),
                    }
                    else:
                        with global_profiler.profile_operation("treat_output:turns_and_regions"):
                            if ens_save_idx is None:
                                ens_save_idx = self.traj_data.get(pn_old, {}).get("ens_save_idx", ens_num)
                            st, end, valid = out_traj.check_turns(self.interfaces)

                            s_offset, e_offset = 0, 0
                            if not valid:
                                logger.warning(
                                    "Path does not have valid turns, cannot load staple path."
                                )
                                raise ValueError(f"Path does not have valid turns. {st}, {end}, {out_traj.get_orders_array()}")
                            if (out_traj.pptype is None or len(out_traj.pptype[1]) < 3):
                                raise ValueError(f"Path does not have valid pptype, cannot load staple path. pptype: {out_traj.pptype}")
                                pptype = out_traj.get_pptype(self.interfaces, self.ensembles[ens_num + 1]['interfaces'])
                            else:
                                assert out_traj.pptype[0] == ens_num, f"Ensemble number mismatch: expected {ens_num}, got {out_traj.pptype[0]}"
                                pptype = out_traj.pptype[1]
                            if ens_num not in out_traj.sh_region.keys() or len(out_traj.sh_region[ens_num]) != 2:
                                oriented = out_traj.get_oriented_sh_region(
                                    list(self.interfaces), list(self.ensembles[ens_num + 1]['interfaces']), self.rgen
                                )
                                if oriented is not None:
                                    sh_region = oriented[0]
                                else:
                                    try:
                                        sh_region = out_traj.get_sh_region(self.interfaces, self.ensembles[ens_num + 1]['interfaces'])
                                    except ValueError as err:
                                        logger.warning(
                                            "treat_output: path %s has no shooting region in ensemble %s (%s).",
                                            out_traj.path_number, ens_num, err,
                                        )
                                        sh_region = None
                                if sh_region is not None:
                                    out_traj.sh_region[ens_num] = sh_region
                                else:
                                    out_traj.sh_region.pop(ens_num, None)
                            else:
                                sh_region = out_traj.sh_region[ens_num]
                        if st[1] == end[1]:
                            if st[1] == 0:
                                # Both turns at A (the path starts and ends in A): the turn above is at the
                                # interface nearest the path's maximum (`_a_side_offsets`), in every ensemble.
                                s_offset, e_offset = self._a_side_offsets(
                                    self.interfaces, out_traj.ordermax[0], pptype, ens_num
                                )
                            elif st[1] == len(self.interfaces) - 1:
                                # Both turns at B (the path starts and ends in B): the turn below is at the
                                # interface nearest above the path's minimum, at the end given by the stored
                                # orientation (`_b_side_offsets`), in every ensemble. In the last ensemble every path
                                # type is accepted and the stored pptype is the label of the shot segment before the
                                # extension (staple_sh), so a path whose forward part stopped at L and was then
                                # extended back into B carries "RML" although both of its turns are at B; the
                                # orientation does not depend on it. The turn cannot be at B itself there (n - 2).
                                s_offset, e_offset = self._b_side_offsets(
                                    self.interfaces, out_traj.ordermin[0], pptype, ens_num,
                                    last_ens=len(self.ensembles) - 2,
                                    orientation=self._b_side_orientation(out_traj, pptype, self.rgen),
                                )

                        # print(f"{out_traj.path_number}, pptype: {pptype}, sh_region: {sh_region}")
                        self.traj_data[traj_num] = {
                            "ens_save_idx": ens_save_idx,
                            "max_op": out_traj.ordermax,
                            "min_op": out_traj.ordermin,
                            "length": out_traj.length,
                            "adress": out_traj.adress,
                            "weights": out_traj.weights,
                            "frac": np.zeros(self.n, dtype="longdouble"),
                            "ptype": str(st[1] + s_offset) + pptype + str(end[1] + e_offset),
                            "sh_region": out_traj.sh_region,
                            "mc_move": getattr(out_traj, 'generated', 'initial'),
                            "ensemble": ens_num,
                        }
                    traj_num += 1
                # store rejected paths if status match the ones we want to keep
                elif path_status in self.config["output"]["keep_status"]:
                    rej_traj = picked[ens_num]["rej_traj"]
                    rej_traj.path_number = pn_old
                    data_rej = {
                        "path": rej_traj,
                        "dir": os.path.join(
                            os.getcwd(), self.config["simulation"]["load_dir"]
                        ),
                        "status": path_status,
                    }
                    rej_traj = self.pstore.output(self.cstep, data_rej)
                    # remove rejected trajectory files if delete_old = True
                    if self.config["output"]["delete_old"]:
                        for adress in rej_traj.adress:
                            os.remove(adress)
                # queue the displaced path for deletion (accepted moves only;
                # after a rejection pn_old is still the active path)
                if (
                    is_new
                    and self.config["output"].get("delete_old", False)
                    and pn_old > self.n - 2
                ):
                    with global_profiler.profile_operation("treat_output:pn_olds_delete"):
                        self.pn_olds[str(pn_old)] = {
                            "adress": list(self.traj_data[pn_old]["adress"]),
                            "max_op": [float(self.traj_data[pn_old]["max_op"][0])],
                        }
                        self._delete_pn_olds()
                pn_news.append(out_traj.path_number)
                if self.staple_infinite_swap:
                    # Defer self.prob: batch all state updates and compute
                    # the P matrix once after the loop (see below).
                    self._update_state_no_prob(ens_num, out_traj, out_traj.weights)
                else:
                    self.add_traj(ens_num, out_traj, valid=out_traj.weights)

        # record weights
        locked_trajs = self.locked_paths()
        with global_profiler.profile_operation("treat_output:prob"):
            if self._last_prob is None:
                self.prob
        for idx, live in enumerate(self.live_paths()):
            if live not in locked_trajs:
                self.traj_data[live]["frac"] += self._last_prob[:-1][idx, :]

        # write succ data to infretis_data.txt
        if md_items["status"] == "ACC":
            with global_profiler.profile_operation("treat_output:write_pathens"):
                write_to_pathens(self, md_items["pnum_old"])

        self.sort_trajstate()
        cdict = self.config["current"]
        cdict["traj_num"] = traj_num
        cdict["wsubcycles"][md_items["pin"]] += md_items["subcycles"]
        cdict["tsubcycles"] = int(sum(self.config["current"]["wsubcycles"]))
        self.cworker = md_items["pin"]
        
        if self.printing():
            self.print_shooted(md_items, pn_news)
        # save for possible restart
        with global_profiler.profile_operation("treat_output:write_toml"):
            self.write_toml()

        return md_items


    def pattern_header(self):
        """Write pattern0 header."""
        pattern_file = self.config["output"].get("pattern_file")
        if self.toinitiate == 0 and pattern_file:
            restarted = self.config["current"].get("restarted_from")
            writemode = "a" if restarted else "w"
            with open(pattern_file, writemode) as fp:
                fp.write(
                    "# Worker\tMD_start [s]\t\twMD_start [s]\twMD_end"
                    "[s]\tMD_end [s]\t Dask_end [s]"
                    f"\tEnsembles\t{self.start_time}\n"
                )

    def load_paths(self, paths):
        """Load paths."""
        size = self.n - 1
        interfaces = self.config["simulation"]["interfaces"]
        # we add all the i+ paths.
        for i in range(size - 1):
            st, end, valid = paths[i+1].check_turns(interfaces)

            s_offset, e_offset = 0, 0
            if size <= 3:
                chk_intf = paths[i+1].check_interfaces(self.ensembles[i + 1]['interfaces'])
                pptype = str((chk_intf[0] if chk_intf[0] is not None else "") + chk_intf[2] + (chk_intf[1] if chk_intf[1] is not None else ""))
                sh_region = (1, len(paths[i+1].phasepoints)-1)
            else:
                pptype = paths[i+1].get_pptype(interfaces, self.ensembles[i + 1]['interfaces'])
                paths[i + 1].pptype = (i, pptype)
                try:
                    sh_region = paths[i+1].get_sh_region(interfaces, self.ensembles[i + 1]['interfaces'])
                except ValueError as err:
                    # Valid in the ensemble (pptype, turns: swaps work) but no frame to shoot from:
                    # no region is stored, staple_sh then rejects shooting moves from it (NSG).
                    logger.warning(
                        "load_paths: path %s has no shooting region in ensemble %s (%s); loaded without one.",
                        paths[i+1].path_number, i, err,
                    )
                    sh_region = None
                # A path crossing the window twice (both ends in A or in B):
                # the region and pptype follow the path's orientation.
                oriented = paths[i+1].get_oriented_sh_region(
                    list(interfaces), list(self.ensembles[i + 1]['interfaces']), self.rgen
                )
                if oriented is not None:
                    sh_region, pptype = oriented
            if st[1] == end[1] == 0:
                # As in treat_output: both turns at A, the turn above is at the interface nearest the maximum.
                s_offset, e_offset = self._a_side_offsets(interfaces, paths[i+1].ordermax[0], pptype, i)
            elif st[1] == end[1] == len(interfaces) - 1:
                # As in treat_output: both turns at B, the turn below is at the interface nearest above the minimum,
                # at the end given by the stored orientation.
                s_offset, e_offset = self._b_side_offsets(
                    interfaces, paths[i+1].ordermin[0], pptype, i, last_ens=len(self.ensembles) - 2,
                    orientation=self._b_side_orientation(paths[i+1], pptype, self.rgen),
                )
            if not valid:
                logger.warning("Path does not have valid turns, cannot load staple path.")
                raise ValueError("Path does not have valid turns.")
            
            paths[i + 1].pptype = (i, pptype)
            if sh_region is not None:
                paths[i + 1].sh_region[i] = sh_region
            else:
                paths[i + 1].sh_region.pop(i, None)
            paths[i + 1].weights = calc_cv_vector(
                paths[i + 1],
                interfaces,
                self.mc_moves,
                cap=self.cap,
            )
            self.add_traj(
                ens=i,
                traj=paths[i + 1],
                valid=paths[i + 1].weights,
                count=False,
            )
            pnum = paths[i + 1].path_number
            frac = self.config["current"]["frac"].get(
                str(pnum), np.zeros(size + 1)
            )
            self.traj_data[pnum] = {
                "ens_save_idx": i + 1,
                "max_op": paths[i + 1].ordermax,
                "min_op": paths[i + 1].ordermin,
                "length": paths[i + 1].length,
                "adress": paths[i + 1].adress,
                "weights": paths[i + 1].weights,
                "frac": np.array(frac, dtype="longdouble"),
                "ptype": str(st[1] + s_offset) + pptype + str(end[1] + e_offset),
                "sh_region": paths[i+1].sh_region,
                "mc_move": getattr(paths[i + 1], 'generated', 'initial'),
                "ensemble": i,
            }
        # add minus path:
        paths[0].weights = (1.0,)
        pnum = paths[0].path_number
        self.add_traj(
            ens=-1, traj=paths[0], valid=paths[0].weights, count=False
        )
        frac = self.config["current"]["frac"].get(
            str(pnum), np.zeros(size + 1)
        )
        chk_intf0 = paths[0].check_interfaces(self.ensembles[0]['interfaces'])
        self.traj_data[pnum] = {
            "ens_save_idx": 0,
            "max_op": paths[0].ordermax,
            "min_op": paths[0].ordermin,
            "length": paths[0].length,
            "weights": paths[0].weights,
            "adress": paths[0].adress,
            "frac": np.array(frac, dtype="longdouble"),
            "ptype": str((chk_intf0[0] if chk_intf0[0] is not None else "") + chk_intf0[2] + (chk_intf0[1] if chk_intf0[1] is not None else "")),
            "mc_move": getattr(paths[0], 'generated', 'initial'),
            "ensemble": -1,
        }

    @staticmethod
    def _a_side_offsets(interfaces, order_max, pptype, ens_num):
        """(s_offset, e_offset) of a staple path whose both turns are at A (check_turns: a path that starts and ends in
        A has start and end turn 0, whatever its maximum).

        One of the two turns is the turn above: the interface nearest below the path's maximum, as in
        `staple_path._turn_from_end` (index = number of interfaces below the maximum, minus 1). It is the start
        turn for an "RML" shot (the extension was prepended), else the end turn. Without this offset a path that
        reaches beyond the first interfaces above A would be labelled (0, 0) (dropped by iSTAR) or, in [0+], (0, 1)
        whatever its maximum; the iSTAR local crossing probabilities of the windows next to A were then 2-5 times too
        low (loop_z_dp2, 2026-12-16; checked against brute-force Brownian dynamics). Floors: 1 in [1+] (as before),
        1 for an LMR/RML shot in [0+] (it crossed lambda_1), 0 elsewhere (0LML0 stays (0, 0))."""
        top = max(int(np.searchsorted(interfaces, order_max)) - 1, 0)
        if ens_num == 1 or (ens_num == 0 and pptype in ("LMR", "RML")):
            top = max(top, 1)
        return (top, 0) if pptype == "RML" else (0, top)

    @staticmethod
    def _b_side_offsets(interfaces, order_min, pptype, ens_num, last_ens=None, orientation=None):
        """(s_offset, e_offset) of a staple path whose both turns are at B: the mirror of `_a_side_offsets`.

        `check_turns` gives a path that starts and ends in B start and end turn n - 1, whatever its minimum (as it
        gives (0, 0) to a path in A). One of the two turns is the turn below: the interface nearest above the path's
        minimum (the offsets are <= 0). `orientation` ("start"/"end", `StaplePath.orientation`, stored when the path
        was made) says which end it is; without one it is the start turn for an "LMR" shot (the mirror of the "RML"
        shot of the A side: the extension was prepended), else the end turn. Without this offset a path that went down beyond the
        last window was labelled (n - 1, n - 1) in the middle ensembles, which carries no information about where it
        turned, so the windows next to B miss these paths (the mirror of the A-side error).

        Cap: n - 2 in the last ensemble (`last_ens`, as in `treat_output`), where the turn cannot be at B itself.
        Elsewhere the turn can only be at n - 1 for a path that stays above the last window, which has no offset."""
        n = len(interfaces)
        low = min(int(np.searchsorted(interfaces, order_min, side="right")), n - 1)
        if last_ens is not None and ens_num == last_ens:
            low = min(low, n - 2)
        off = low - (n - 1)
        at_start = (pptype == "LMR") if orientation is None else (orientation == "start")
        return (off, 0) if at_start else (0, off)

    @staticmethod
    def _b_side_orientation(path, pptype, rgen):
        """The stored orientation of a B-side path. An LML/RMR path whose orientation is still open (it was loaded:
        the orientation is not saved) is drawn here, 1/2 each as the coin of `staple_extender`, and stored on the
        path, as `StaplePath.get_oriented_sh_region` does. For LMR/RML the pptype fixes the end: None is returned."""
        ori = getattr(path, "orientation", None)
        if ori is None and pptype in ("LML", "RMR") and hasattr(path, "orientation"):
            ori = path.orientation = "start" if rgen.random() < 0.5 else "end"
        return ori

    def initiate_ensembles(self):
        """Create all the ensemble dicts from the *toml config dict."""
        intfs = self.config["simulation"]["interfaces"]
        lambda_minus_one = self.config["simulation"]["tis_set"][
            "lambda_minus_one"
        ]
        ens_intfs = []

        # set intfs for [0-] and [0+]
        if lambda_minus_one is not False:
            ens_intfs.append(
                [lambda_minus_one, (lambda_minus_one + intfs[0]) / 2, intfs[0]]
            )
        else:
            ens_intfs.append([float("-inf"), intfs[0], intfs[0]])
        ens_intfs.append([intfs[0], intfs[0], intfs[1]])

        # set interfaces and set detect for [1+], [2+], ...
        # reactant, product = intfs[0], intfs[-1]
        for i in range(len(intfs) - 2):
            ens_intfs.append([intfs[i], intfs[i + 1], intfs[i + 2]])

        # create all path ensembles
        pensembles = {}
        for i, ens_intf in enumerate(ens_intfs):
            pensembles[i] = {
                "interfaces": tuple(ens_intf),
                "all_intfs": tuple(self.interfaces),
                "tis_set": self.config["simulation"]["tis_set"],
                "mc_move": "st_" + str(self.config["simulation"]["shooting_moves"][i]) if i > 0 else self.config["simulation"]["shooting_moves"][i],
                "ens_name": f"{i:03d}",
                "must_cross_M": True if i > 0 else False,
                "start_cond": "R" if not lambda_minus_one and i == 0 else ["L", "R"],
                "visual_validation": self.visual_validation,  # Pass visual validation setting to each ensemble
                # NOTE: never store `self` here: the ensemble dicts are pickled
                # to the workers and the returned copies are stored back, so a
                # reference to the state nests copies of it every cycle (memory
                # blow-up, OOM).
            }

        self.ensembles = pensembles

    @profiled
    def sort_trajstate(self):
        """Sort trajs and calculate P matrix.
        
        Enhanced version that can handle deadlocks by detecting cycles
        and using a more sophisticated swap strategy when needed.
        """
        if self.toinitiate != -1:
            self._last_prob = None
            self.prob
            return
            
        needstomove = [
            self.state[idx][:-1][idx] == 0 for idx in range(self.n - 1)
        ]
        
        # Track attempts to detect infinite loops
        attempt_count = 0
        max_attempts = self.n * 2  # Reasonable limit
        previous_states = []
        
        while True in needstomove and self.toinitiate == -1:
            attempt_count += 1
            
            # Check for infinite loop by comparing current state
            current_state_key = tuple(needstomove)
            if current_state_key in previous_states:
                logger.info("Detected potential infinite loop in sort_trajstate, using advanced resolution.")
                logger.info(f"Before deadlock resolution, state:\n{self.state}")
                logger.info(f"Needstomove pattern: {needstomove}")
                self._resolve_deadlock()
                logger.info(f"After deadlock resolution, state:\n{self.state}")
                break
            previous_states.append(current_state_key)
            
            # Safety check to prevent runaway loops
            if attempt_count > max_attempts:
                logger.warning(f"sort_trajstate exceeded {max_attempts} attempts, using advanced resolution.")
                self._resolve_deadlock()
                break
            
            # Original algorithm: try to fix the first problematic ensemble
            ens_idx = list(needstomove).index(True)
            locks = self.locked_paths()
            
            try:
                zero_idx = list(self.state[ens_idx][1:-1]).index(0) + 1
                avail = [1 if i != 0 else 0 for i in self.state[:, zero_idx]]
                avail = [
                    j if self._trajs[i].path_number not in locks else 0
                    for i, j in enumerate(avail[:-1])
                ]
                
                if 1 not in avail:
                    # No trajectory is available for this ensemble - deadlock
                    logger.warning("No available trajectory found for simple swap, using advanced resolution.")
                    self._resolve_deadlock()
                    break
                
                trj_idx = avail.index(1)
                self.swap(ens_idx, trj_idx)
                
            except (ValueError, IndexError) as e:
                # Error in finding swap candidate - use advanced resolution
                logger.warning(f"Error in simple swap resolution ({e}), using advanced resolution.")
                self._resolve_deadlock()
                break
                
            # Recalculate which ensembles still need fixing
            needstomove = [
                self.state[idx][:-1][idx] == 0 for idx in range(self.n - 1)
            ]
        
        self._last_prob = None
        self.prob

    @profiled
    def _resolve_deadlock(self):
        """Concise direct/cycle deadlock resolution for arbitrary matrices.
        
        Uses a two-phase approach:
        1. Try direct swaps first (simplest case)
        2. For remaining problems, use small targeted permutations
        
        This algorithm avoids complex backtracking while handling most cases.
        """
        logger.info("Attempting deadlock resolution...")
        logger.info(f"Before deadlock resolution, state:\n{self.state}") 
        n = self.n - 1  # Exclude ghost ensemble
        
        # Get unlocked trajectories
        unlocked_trajs = []
        for i in range(n):
            if self._locks[i] == 0:
                unlocked_trajs.append(i)
        
        # Stage 1: Simple swap strategy
        logger.info("Stage 1: Trying simple swaps...")
        problems = [i for i in range(n) if self._locks[i] == 0 and self.state[i, i] == 0]
        
        # Step 1: Find problematic ensembles (diagonal = 0)
        for ens_idx in problems:
            # Find any trajectory with non-zero weight for this ensemble
            for traj_idx in unlocked_trajs:
                if self.state[traj_idx, ens_idx] != 0 and self.state[ens_idx, traj_idx] != 0:
                    logger.info(f"  Simple swap: {ens_idx} <-> {traj_idx}")
                    self.swap(ens_idx, traj_idx)
                    break
        
        # Check if simple swaps worked
        problems_after = [i for i in range(n) if self._locks[i] == 0 and self.state[i, i] == 0]
        if not problems_after:
            logger.info("Simple swaps resolved deadlock!")
            return
        
        # Stage 2: Find valid permutation via backtracking
        logger.info(f"Simple swaps failed. Problems remain: {problems_after}")
        logger.info("Stage 2: Searching for valid permutation...")
        
        # Find a valid permutation: a perfect matching of the unlocked trajectories to the unlocked
        # ensembles (augmenting paths, O(n * edges)). The former recursive backtracking is exponential on
        # sparse, banded matrices like the staple ones (39 ensembles: it did not finish).
        # target_ens[traj] = ensemble where trajectory 'traj' should go
        target_ens = [-1] * n
        for locked_idx in range(len(self._locks)):
            if locked_idx < n and self._locks[locked_idx] > 0:
                target_ens[locked_idx] = locked_idx  # Locked trajectory stays in its ensemble
        free_trajs = [t for t in range(n) if self._locks[t] == 0]
        owner = {}                                  # ensemble -> trajectory

        def augment(traj, seen):
            for ens_idx in unlocked_trajs:
                if self.state[traj, ens_idx] != 0 and ens_idx not in seen:
                    seen.add(ens_idx)
                    if ens_idx not in owner or augment(owner[ens_idx], seen):
                        owner[ens_idx] = traj
                        return True
            return False

        if all(augment(t, set()) for t in free_trajs):
            for ens_idx, traj in owner.items():
                target_ens[traj] = ens_idx
        else:
            target_ens = None

        if target_ens is None:
            logger.error("FATAL: No valid permutation exists!")
            logger.error(f"self.state:\n{self.state}")
            logger.error(f"unlocked_trajs: {unlocked_trajs}")
            logger.error(f"locked: {list(self._locks)}")
            raise RuntimeError("Deadlock cannot be resolved - no valid permutation exists")
        
        logger.info(f"Found valid permutation: {target_ens}")
        logger.info(f"  (target_ens[traj] = ensemble where trajectory 'traj' goes)")
        
        # Stage 3: Apply permutation via cycle decomposition
        logger.info("Stage 3: Applying permutation via swaps...")
        self._apply_permutation_via_swaps(target_ens)
        
        # Verify success
        final_problems = [i for i in range(n) if i not in self._locks and self.state[i, i] == 0]
        if final_problems:
            logger.error(f"FATAL: Deadlock resolution failed. Problems: {final_problems}")
            raise RuntimeError("Deadlock resolution failed")
        
        logger.info("Deadlock resolved successfully!")

    def _apply_permutation_via_swaps(self, target_ens):
        """Apply a permutation using cycle decomposition and swaps.
        
        Args:
            target_ens: List where target_ens[traj] = ensemble where trajectory 'traj' should go
        
        The key insight:
        - Currently: trajectory i is in position (ensemble) i
        - Goal: trajectory i should be in position target_ens[i]
        - swap(i, j) swaps the trajectories at positions i and j
        
        We need to compute the inverse permutation first:
        - If target_ens[traj] = ens, then we want trajectory 'traj' at position 'ens'
        - So position[ens] should have trajectory 'traj'
        - This means: inv_perm[ens] = traj
        """
        n = len(target_ens)
        
        # Compute inverse permutation: which trajectory goes to each position
        inv_perm = [-1] * n
        for traj in range(n):
            ens = target_ens[traj]
            inv_perm[ens] = traj
        
        logger.debug(f"  Inverse permutation (which traj goes to each position): {inv_perm}")
        
        # Now apply cycles on the inverse permutation
        visited = [False] * n
        
        for start in range(n):
            if visited[start] or self._locks[start] > 0:
                continue
            
            # Find cycle starting at position 'start'
            cycle = []
            current = start
            while not visited[current]:
                visited[current] = True
                cycle.append(current)
                current = inv_perm[current]
            
            # Apply cycle via swaps (if cycle length > 1)
            if len(cycle) > 1:
                logger.debug(f"  Applying cycle: {cycle}")
                for i in range(len(cycle) - 1):
                    self.swap(cycle[i], cycle[i + 1])

def write_to_pathens(state, pn_archive):
    """Write data to infretis_data.txt."""
    traj_data = state.traj_data
    size = state.n

    with open(state.data_file, "a") as fp:
        for pn in pn_archive:
            string = ""
            string += f"\t{pn:3.0f}\t"
            string += f"{traj_data[pn]['length']:5.0f}" + "\t"
            string += f"{traj_data[pn]['max_op'][0]:8.5f}" + "\t"
            string += f"{traj_data[pn]['min_op'][0]:8.5f}" + '\t'
            string += f"{traj_data[pn]['ptype']}" + '\t'
            frac = []
            weight = []
            if len(traj_data[pn]["weights"]) == 1:
                f0 = traj_data[pn]["frac"][0]
                w0 = traj_data[pn]["weights"][0]
                frac.append("----" if f0 == 0.0 else str(f0))
                weight.append("----" if f0 == 0.0 else str(w0))
                frac += ["----"] * (size - 2)
                weight += ["----"] * (size - 2)
            else:
                frac.append("----")
                weight.append("----")
                for w0, f0 in zip(
                    traj_data[pn]["weights"][:-1], traj_data[pn]["frac"][1:-1]
                ):
                    frac.append("----" if f0 == 0.0 else str(f0))
                    weight.append("----" if f0 == 0.0 else str(w0))
            fp.write(
                string + "\t".join(frac) + "\t" + "\t".join(weight) + "\t" 
                + str(traj_data[pn].get("mc_move", "unknown")) + "\t" + str(traj_data[pn].get("ensemble", "unknown")) + "\t\n"
            )
            traj_data.pop(pn)