"""Adapter for CVRP and VRPTW: thin wrappers around the existing routing code.

Behaviour-preserving by construction: every method calls the code the core used
to call directly, in the same order, with the same random generators.
"""
import typing

import numpy as np

from datastructures import PARAM_NEDGES_TYPE, PARAM_UI_DIM, PARAM_UP_DIM, PARAM_VI_DIM, PARAM_VP_DIM
from historyHH import embed_sample, applyHeuristics
from beamHH import list_routes, constrainedBeamHH
from inferance import E2E_model_inference, E2E_heatmap_function, heatmap_chunk_size, get_instance_settings, construct_routes_from_predictions
from distoryHH import destroy_edges, adj_matrix_to_routes, complete_solution, route_to_adj_matrix
from ALNSLocal import ALNSLocal
from VRPSolution import Solution

from problems.base import ProblemAdapter, ProblemModule

# Instances with more node pairs than this score Hellinger jumps with edge lists (about 2,000 nodes)
HELLINGER_DENSE_PAIRS = 2**22


class VRPAdapter(ProblemAdapter) :
    WARM_START_RETRIES = 3

    def __init__(self, instance, problem_type : str) -> None :
        assert problem_type in ("cvrp", "vrptw"), f"Unknown routing problem {problem_type}"
        self.instance     = instance
        self.problem_type = problem_type
        self.n_moves      = PARAM_NEDGES_TYPE
        self.ui_dim       = PARAM_UI_DIM
        self.up_dim       = PARAM_UP_DIM
        self.vi_dim       = PARAM_VI_DIM
        self.vp_dim       = PARAM_VP_DIM
        self.n_elements   = instance.nNodes
        self.code_length  = instance.nNodes - 1 + 2 * instance.nVehicles

    def new_solution(self, rng = None) -> Solution :
        sol = Solution(self.instance)
        if rng is not None :
            sol.setRandom(rng)
        return sol

    def set_rng(self, solution : Solution, rng) -> None :
        solution.setRandom(rng)

    def copy_into(self, target : Solution, source : Solution) -> None :
        target.copySolution(source)

    def initial_solution(self, solution : Solution) -> None :
        solution.savingsMethod()

    def warm_start(self, current : Solution, seed : int, iterations : int) :
        # The runs below share and mutate current: ALNS.setInitalSol keeps a
        # reference to it, it does not copy. Kept as is, to keep trajectories.
        best_algorithm = None ; best_value = None
        for startid in range(self.WARM_START_RETRIES) :
            algorithm = ALNSLocal(self.instance)
            algorithm.setSeed(seed ^ ((startid * 982451653) % 2**32))
            algorithm.setIterLimit(iterations)
            algorithm.setInitalSol(current)
            algorithm.setOutput(False)
            algorithm.solve()
            if best_algorithm is None or best_value > algorithm.best.getTotalCost() :
                best_value = algorithm.best.getTotalCost()
                best_algorithm = algorithm
            del algorithm
        current.copySolution(best_algorithm.best)
        chain = [ (h[2], list(sol.values())[0]) for (_, _, h, sol) in best_algorithm.history ]
        return (best_algorithm.best, chain)

    def apply_move(self, move_id : int, solution : Solution) -> None :
        applyHeuristics(move_id, solution)

    def cost(self, solution : Solution) -> float :
        return solution.getTotalCost()

    def is_feasible(self, solution : Solution) -> bool :
        return solution.isFeasible()

    def embed(self, solution : Solution) :
        return embed_sample(solution, problem_type=self.problem_type)

    def decode(self, code, solution : Solution, item_id : typing.Optional[ int ] = None) -> Solution :
        solution.routes = list_routes(code)
        solution.updateSolution()
        if item_id is not None :
            solution.Id = f"{item_id}"
        return solution


class VRPHeatmapModule(ProblemModule) :
    """The routing jump: the E2E heat-map model, decoded greedily from the best
    solution of the active basin ('simple', first two jumps) or from the most
    diverse heat-map ('Hellinger'), and after iteration 127 a constrained beam
    search around the best routes first. Moved here unchanged from HyperHeuristic.
    """
    BEAM_AFTER_ITERATION = 127
    SIMPLE_JUMPS = 2

    def __init__(self, instance, E2E_model, device_id : int = 0, beam_width : int = 256) -> None :
        self.instance  = instance
        self.E2E_model = E2E_model
        self.device_id = device_id
        self.beam      = constrainedBeamHH(instance, beam_width=beam_width)
        # Hellinger jump options. 'binary' uses a 0/1 complement of the reference mask; 'stock'
        # reproduces the released behaviour, in which the mask is inverted with ~ on uint8
        # (254/255 instead of 0/1). Candidates: each basin's best solution ('basin_best') or
        # all solutions ('all', released).
        self.hellingerReference  = 'binary'
        self.hellingerCandidates = 'basin_best'
        # Replace the jump network's zero-weight attention by a basin mean (less memory and time
        # per jump call). Applies only when the loaded query and key weights are zero; it changes
        # float rounding, so seeded runs differ from the released code.
        self.jumpBasinMean = True
        # Encode only the active basin for the beam's heat-map (autoresearch card 0012). The beam
        # reads one row, the active basin's best; with the basin-mean shortcut no layer crosses
        # basins, so the row is the full-history row up to float rounding, at a fraction of the
        # cost. Applies only when the shortcut acts in every layer. False gives the old behaviour.
        self.jumpActiveBasin = True

    # True when no layer of the jump backbone can mix basins: the basin-mean shortcut is on and
    # every transformer layer's attention weights are zero (a retrained network falls back).
    def beamReadsActiveBasin(self) -> bool :
        layers = getattr(self.E2E_model, 'transs', None)
        return bool(self.jumpActiveBasin and self.jumpBasinMean and layers and not self.E2E_model.training
                    and all(layer.attention_is_uniform() for layer in layers))

    # The released jump behaviour (all three options above at their original values)
    def use_released_jump(self) -> None :
        self.hellingerReference  = 'stock'
        self.hellingerCandidates = 'all'
        self.jumpBasinMean = False
        self.jumpActiveBasin = False

    def prepare(self) -> None :
        # Instance arrays for decoding heat-maps into routes, and the network options
        (self.DEMANDS, self.SERVICE_TIMES, self.TIME_WINDOWS, self.DISTANCE_MATRIX, self.VEHICULE_CAPACITY, self.NUMBER_VEHICULES) = get_instance_settings(self.instance)
        for layer in getattr(self.E2E_model, 'transs', []) :
            layer.basin_mean_shortcut = bool(self.jumpBasinMean)

    def jump(self, history, best_code, iteration : int, n_jumps : int, rng) :
        if iteration > self.BEAM_AFTER_ITERATION and (sol := self.predictBeam(history, best_code)) != None : # Try constrained beam
            return (sol, "beam")
        return (self.predictJump(history, rng, type='simple' if n_jumps < self.SIMPLE_JUMPS else 'Hellinger'), "jump")

    # This routine drills around the local minimum
    def predictBeam(self, history, t : np.ndarray) -> typing.Optional[ Solution ] :
        # Perform inference of the heat-map model
        # Only the heat-map of the best solution of the active basin is needed
        active = self.beamReadsActiveBasin()
        data = history.sample(1 if active else None)
        (_, heatmaps) = E2E_heatmap_function(data, model=self.E2E_model, device_ids=[self.device_id,])
        local_area = data.n[:-1].sum()
        sol_id = np.argmin(history.get_cost(len(history) - 1))
        assert not active or (len(data.n) == 1 and 0 <= sol_id < int(data.n[0])), "active-basin sample must hold one basin containing sol_id"
        pa = heatmaps([int(local_area + sol_id),])[0].reshape(history.NUMBER_NODES, history.NUMBER_NODES)
        # The backbone outputs held by heatmaps are not needed during the beam search
        del heatmaps, data
        # Run the constrained beam search on the most mutated routes
        (cost, t_new) = self.beam.constrained_partial_beam_search_vrp(pa, t)
        assert (1 + t_new.size - (t_new == t_new[0]).sum() == history.NUMBER_NODES).item() , "Inconsistent route generated in the cnstrained beam search"
        if cost == float('inf') :
            return None
        # Wrap the best route in the solution
        self.beam.solution.routes = list_routes(t_new)
        self.beam.solution.updateSolution()
        return self.beam.solution

    def predictJump(self, history, rng, type : str = 'simple') -> Solution :
        assert type.lower() == 'simple' or type.lower() == 'hellinger' , "Unknown type of jump filtration: should be either simple or hellinger"
        data = history.sample()
        local_area = data.n[:-1].sum()

        # Perform inference of the solution-mixing layers; heat-maps are computed on request
        (n_solutions, heatmaps) = E2E_heatmap_function(data, model=self.E2E_model, device_ids=[self.device_id,])

        # Construct the solution
        if type.lower() == 'simple' : # simple selector
            # Strategy 1. Jump *from* the local minimum
            sol_id = np.argmin(history.get_cost(len(history) - 1))
            prediction = heatmaps([int(local_area + sol_id),])[0].reshape(history.NUMBER_NODES, history.NUMBER_NODES)
            del heatmaps
        else                        : # Hellinger selector
            # Strategy 2. Jump *into* the most diverse proposal
            # Large instances use edge lists for the references (dense N x N arrays per basin
            # would take tens of GB at 10,000 nodes); smaller ones keep the dense form.
            if history.NUMBER_NODES * history.NUMBER_NODES > HELLINGER_DENSE_PAIRS :
                (prediction, best_distance) = self.hellinger_sparse(history, data, n_solutions, heatmaps)
            else :
                # Stage 2.1. Create matrices for all discovered minimims
                reference_solutions = np.zeros(shape=(len(history), history.NUMBER_NODES, history.NUMBER_NODES), dtype=np.bool)
                for i in range(len(history)) :
                    t = history[i].t[np.argmin(history.get_cost(i)), :]
                    # Mask where at least one element in the pair is not the depot
                    depot = t[0]
                    pairs_first = t[:-1] ; pairs_second = t[1:]
                    mask = (pairs_first != depot) | (pairs_second != depot)
                    reference_solutions[i, pairs_first[mask], pairs_second[mask]] = True
                reference_solutions = reference_solutions.reshape(len(history), -1)
                # Stage 2.2. Compute generalized cosine distances within the explored set (to debias contributions of similar solutions)
                # Note. We need to use a symmetric metric that account for normalization otherwise it is problematic to compute dissimilarities
                reference_solutions = reference_solutions.astype(np.uint8) # uint8 is for performance
                ref_norm = np.sqrt(np.sum(reference_solutions, axis=1, dtype=np.float32))
                ref_norm = np.clip(ref_norm[:, None] * ref_norm[None, :], 1e-8, None)
                # Shared edges are counted in float: a uint8 product wraps above 255 edges
                ref_float = reference_solutions.astype(np.float32)
                cos_similarity = (ref_float @ ref_float.T) / ref_norm
                del ref_float
                w_k  = 1. / (1.e-8 + cos_similarity.sum(axis=1))
                # Stage 2.3. Compute generalized weighted Hellinger distances
                # For each entry (i,j) in the adjacency matrices:
                #   - If A_ij == 1, compute the term 1 − sqrt(B_ij)
                #   - If A_ij == 0, compute the term 1 − sqrt(1 - B_ij)
                # Sum all these terms over all entries (i,j).
                # The generalized Hellinger distance will be the square root of the resulting sum.
                if self.hellingerReference == 'binary' :
                    complement = (1 - reference_solutions).astype(np.uint8)
                else :
                    complement = ~reference_solutions
                if self.hellingerCandidates == 'basin_best' :
                    offsets = np.concatenate(([0], np.cumsum(data.n[:-1])))
                    candidates = [int(offsets[i] + np.argmin(history.get_cost(i))) for i in range(len(history))]
                else :
                    candidates = list(range(n_solutions))
                # The heat-maps are scored a few solutions at a time and only the most distant one is kept.
                # The distance formula is the one used for the full set, applied per chunk.
                # Each reference is applied in turn, so the temporaries are [chunk, N*N] rather than
                # [chunk, references, N*N]; every sum runs over the same values in the same order.
                chunk = heatmap_chunk_size(history.NUMBER_NODES, len(history))
                best_distance = None ; prediction = None
                for start in range(0, len(candidates), chunk) :
                    predictions = heatmaps(candidates[start : start + chunk])
                    miss_one  = 1. - np.sqrt(     predictions)
                    miss_zero = 1. - np.sqrt(1. - predictions)
                    term_ones  = np.empty((len(predictions), len(reference_solutions)), dtype=np.result_type(miss_one, reference_solutions))
                    term_zeros = np.empty_like(term_ones)
                    for r in range(len(reference_solutions)) :
                        term_ones[:, r]  = (miss_one  * reference_solutions[r]).sum(axis=-1)
                        term_zeros[:, r] = (miss_zero * complement[r]).sum(axis=-1)
                    hellinger_distance = np.dot(np.sqrt(term_ones + term_zeros), w_k)
                    # Stage 2.4. Form the most diverse solution (first maximum, as np.argmax over all solutions)
                    k = np.argmax(hellinger_distance)
                    if best_distance is None or hellinger_distance[k] > best_distance :
                        best_distance = hellinger_distance[k]
                        prediction = predictions[k].reshape(history.NUMBER_NODES, history.NUMBER_NODES).copy()
            del heatmaps

        sol = Solution(self.instance)
        sol.setRandom(rng)
        sol.routes = construct_routes_from_predictions( prediction, self.DEMANDS, self.TIME_WINDOWS, self.SERVICE_TIMES, self.DISTANCE_MATRIX, self.VEHICULE_CAPACITY)
        sol.updateSolution()
        return sol
    
    # Hellinger selector with each reference solution stored as its list of edges.
    # The weights w_k are the same numbers as in the dense form (edge counts are exact in
    # float32 up to 2**24 edges). The distances add the same terms in another order, so they
    # may differ from the dense form in the last bits.
    def hellinger_sparse(self, history, data, n_solutions, heatmaps) :
        N = history.NUMBER_NODES
        references = []
        for i in range(len(history)) :
            t = history[i].t[np.argmin(history.get_cost(i)), :]
            depot = t[0]
            pairs_first = t[:-1] ; pairs_second = t[1:]
            mask = (pairs_first != depot) | (pairs_second != depot)
            references.append(np.unique(pairs_first[mask].astype(np.int64) * N + pairs_second[mask]))
        counts = np.array([len(r) for r in references], dtype=np.float32)
        overlap = np.array([[len(np.intersect1d(a, b, assume_unique=True)) for b in references] for a in references], dtype=np.float32)
        ref_norm = np.sqrt(counts)
        ref_norm = np.clip(ref_norm[:, None] * ref_norm[None, :], 1e-8, None)
        w_k = 1. / (1.e-8 + (overlap / ref_norm).sum(axis=1))
        # The complement of a reference is 1 off its edges and 0 on them; the released ('stock')
        # form inverts uint8 values and gives 255 and 254 instead.
        (off_edge, on_edge) = (255., 254.) if self.hellingerReference != 'binary' else (1., 0.)
        if self.hellingerCandidates == 'basin_best' :
            offsets = np.concatenate(([0], np.cumsum(data.n[:-1])))
            candidates = [int(offsets[i] + np.argmin(history.get_cost(i))) for i in range(len(history))]
        else :
            candidates = list(range(n_solutions))
        chunk = heatmap_chunk_size(N, 1)
        best_distance = None ; prediction = None
        for start in range(0, len(candidates), chunk) :
            predictions = heatmaps(candidates[start : start + chunk])
            miss_one  = 1. - np.sqrt(     predictions)
            miss_zero = 1. - np.sqrt(1. - predictions)
            all_zero = miss_zero.sum(axis=-1)
            term_ones  = np.stack([miss_one[:, r].sum(axis=-1) for r in references], axis=1)
            term_zeros = np.stack([off_edge * all_zero - (off_edge - on_edge) * miss_zero[:, r].sum(axis=-1) for r in references], axis=1)
            del miss_one, miss_zero
            hellinger_distance = np.dot(np.sqrt(term_ones + term_zeros), w_k)
            k = np.argmax(hellinger_distance)
            if best_distance is None or hellinger_distance[k] > best_distance :
                best_distance = hellinger_distance[k]
                prediction = predictions[k].reshape(N, N).copy()
        return (prediction, best_distance)

    def predictdistroy(self, history, rng, type : str = 'simple') -> Solution :
        assert type.lower() == 'simple' or type.lower() == 'hellinger' , "Unknown type of jump filtration: should be either simple or hellinger"
        rate = 0.3
        if type.lower() == 'simple':
            rate = 0.3
        if type.lower() == 'hellinger':
            rate = 0.5
        data = history.sample()
        (vertices_map, psg2) = history.psg3to2(data)
        local_area = data.n[:-1].sum()

        # Perform inference
        predictions1 = E2E_model_inference(test_samples=[psg2,], model=self.E2E_model, device_ids=[self.device_id,])
        predictions = np.zeros(shape=(data.n.sum(), predictions1.shape[1]), dtype=predictions1[0].dtype)
        predictions[vertices_map] = predictions1[:]

        sol_id = np.argmin(history.get_cost(len(history) - 1))
        prediction = predictions[local_area + sol_id].reshape(history.NUMBER_NODES, history.NUMBER_NODES)
        
        sol = Solution(self.instance)
        sol.setRandom(rng)
        sol = history.get_solution(len(history) - 1, sol_id, sol)
        #sol.routes = ruin_repair(sol.getRoutes(), prediction, self.DEMANDS, self.TIME_WINDOWS, self.SERVICE_TIMES, self.DISTANCE_MATRIX, self.VEHICULE_CAPACITY, 10, 10)
        currAdj =  route_to_adj_matrix(sol.getRoutes(), sol.param.nNodes)
        #prediction = build_combined_score(prediction, self.DISTANCE_MATRIX, 0.01, 0.5)
        currAdj = destroy_edges(currAdj ,  prediction, rate )
        partial_routes = adj_matrix_to_routes(currAdj)
        sol.routes = complete_solution(partial_routes , prediction, self.DISTANCE_MATRIX, self.DEMANDS, self.TIME_WINDOWS, self.SERVICE_TIMES, self.VEHICULE_CAPACITY)
        sol.updateSolution()
        return sol

    
