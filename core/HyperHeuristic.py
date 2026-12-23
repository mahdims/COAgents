import random
import typing
from os import path
import torch as th
import math
import sys
import numpy as np
import time

PARENTDIR = path.abspath(path.join(path.dirname(__file__), '..'))
# sys.path.append(PARENTDIR)
sys.path.append(path.join(PARENTDIR , "./problems/vrp/heuristics/"))
sys.path.append(path.join(PARENTDIR , "./problems/vrp/"))
sys.path.append(PARENTDIR)
sys.path.append(path.join(PARENTDIR , "./model/"))
from ALNSLocal import ALNSLocal
from Algorithm import Algorithm

from ParameterReader import ParameterReader
from VRPSolution import Solution
# This have issues in parallel environment
from datastructures import Sample, PARAM_NEDGES_TYPE, PARAM_UI_DIM, PARAM_VI_DIM, PARAM_VP_DIM, PARAM_UP_DIM, VRP_MAX_DUMMY_DEPOTS
from layerGraphEmbedding import get_rw_landing_probs
from inferance import model_inference, build_load_model, build_load_E2E_model, deploy_model, E2E_model_inference, E2E_heatmap_function, heatmap_chunk_size, get_instance_settings, construct_routes_from_predictions,  beam_search_vrp
from historyHH import HistoryHH
from beamHH import list_routes, constrainedBeamHH
from distoryHH import destroy_edges, adj_matrix_to_routes, complete_solution,  route_to_adj_matrix, build_combined_score, ruin_repair
from problems.vrp import VRPAdapter, VRPHeatmapModule

BASEDIR = path.dirname(path.dirname(path.abspath(__file__)))

STUDENT_WEIGHTS = path.join("model", "weights", "move_student_vrp.npz")   # card 0020
STUDENT_PROBLEMS = ("cvrp", "vrptw")   # the weights are trained on the routing move set only


class HyperHeuristic(Algorithm):
    def __init__(self, instance : ParameterReader, model : th.nn.Module, modelE2E : th.nn.Module, problem_type : str, device_id : int = 0, verbose : bool = True,
                 adapter = None, module = None) -> None :
        if verbose :
            print('''
        HyperHeuristic Version 1.0.1
         - it performs search using conditional rule
         - it supports \'PSG2\' and \'PSG3\' types of graphs in local search
         - it tries a random node if model returns zeros in predictions
         - it jumps using \'simple\' or \'hellinger\' heuristics  
         - it jumps if there are not enough room for local exploration
        ''')

        self.instance = instance
        # Everything the search needs from the problem goes through the adapter (problems/base.py)
        self.adapter = adapter if adapter is not None else VRPAdapter(instance, problem_type)
        # The networks must have been built for this problem's sizes (model/inferance.py build_load_*)
        for net in (model, modelE2E) :
            for (attr, size) in (("ui_dim", self.adapter.ui_dim), ("up_dim", self.adapter.up_dim), ("vi_dim", self.adapter.vi_dim),
                                 ("vp_dim", self.adapter.vp_dim), ("nedge_type", self.adapter.n_moves)) :
                assert getattr(net, attr, size) == size , f"{type(net).__name__}.{attr} = {getattr(net, attr)} does not match the problem adapter ({size})"
        self.set_output = True
        self.timeLimit = 90.0
        self.iterLimit = int(self.timeLimit)
        self.nRemoval = 0
        self.nInsertion = 0
        self.best = self.adapter.new_solution()
        self.initiated = 0
        self.status = False
        self.bestValue = float('inf')
        self.time = 0.0
        self.output = ""
        self.iter = 0
        self.rand = random.Random()
        self.removal = {}
        self.insertion = {}
        self.r = 0.1
        self.BKS = -1
        self.seed = 323435
        self.lastIter2Global = -7
        ## Parameters to tune 
        self.phase1Iter = 8
        self.verbos =  0
        self.temperature = 2
        self.maxPSGsamples = 32 # This is the maximal number of samples in history
        self.maxPSGsolutions = 96 # This is the maximal number of nodes in one search graph
        # After each jump, descend the new basin's root with up to this many first-improvement
        # sweeps over all moves (no network), storing kept steps as a chain. 0 = off.
        self.descendRootSweeps = 0
        # Ablation: no network moves at all; jump again right after the descent.
        self.descendRootNoNetwork = False
        # Iterations charged per basin in the ablation, for the jump's iteration-based switches.
        self.noNetworkIterPerBasin = 21
        # Diagnostic (stage-0 check H0(a)): who picks (solution, move) inside a basin.
        # 'network' is the normal search; see core/stall_policy.py for the others.
        self.stallPolicy = "network"
        self.stallCandidates = 4      # oracles: lowest-key solutions of the basin they look at
        self.stallFree = False        # oracles: keep their lookahead time off the clock
        self.stallGate = False        # oracles: act only when predicted to beat the basin's best
        self.stallCharge = 0.0        # free oracles: seconds still charged per decision
        self.stallTopK = 1            # oracles: uniform pick among this many best pairs
        self.stallWallLimit = float('inf') # free oracles: stop at this wall time anyway
        self.stallCapped = False
        self.focusePeriod  = 2
        self.alwaysAccept = True
        ## The ML related parameter
        self.device_id = device_id
        # Feed the move network only the active basin (PSG2). Its predictions for older basins
        # are masked anyway; on 1000 VRPTW-100 instances the final gap was no worse and solves
        # were 1.8x faster on GPU (docs/results/inference-speed.md). False gives the released
        # behaviour, where the whole history is fed in.
        self.activeBasinOnly = True
        # Call the move network only on a fresh node: at a basin start and after a move that
        # improved on its parent. After a failed move, take a random untried move on the
        # lowest-cost live solution instead (autoresearch card 0009). 0 gives the old behaviour.
        self.moveFreshOnly = 1
        # Distilled student (model/student.py) used instead of the move network at improve sites:
        # network calls after the first of a basin, warm-start basin excluded (autoresearch card 0020).
        # On by default for cvrp/vrptw (owner decision, 2026-12-23); other problems ignore it. False/0/"" = off, the earlier behaviour; True/1 = the in-repo weights STUDENT_WEIGHTS; a string = a weights path,
        # relative to the repository root unless absolute.
        self.moveStudent = True
        self.student = None
        self.studentSite = False
        self.model     = model
        self.E2E_model = modelE2E
        self.problem_type = problem_type
        self.nodeMoveFrequency = {}
        self.best_local = None
        self.history = HistoryHH(verbose=verbose)
        # The jump: decides how to leave a basin and builds the new starting solution.
        # Its options (e.g. the Hellinger options of the routing jump) are set on self.module.
        self.module = module if module is not None else VRPHeatmapModule(instance, modelE2E, device_id=device_id)

    def setSeed(self, seed: int):
        self.seed = seed
        self.rand.seed(seed)

    def setTimeLimit(self, timeLimit: float):
        self.timeLimit = timeLimit

    def setIterLimit(self, iterLimit: int):
        self.iterLimit = iterLimit
        
    def setBKS(self, BKS: float):
        # It only will be used for debuging not for actual algorithm
        self.BKS =  BKS
        
    def setInitalSol(self, sol):
        self.best = sol
        self.initiated = 1

    def setDelta(self, delta: float):
        pass
    
    def getApply(self):
        pass
    def getTransitions(self):
        pass
    
    def algorithmName(self) -> str:
        return "AIHyperHeuristic"
    
    def getTotalCost(self) -> float:
        if self.status:
            return round(self.adapter.cost(self.best) * 1E2) / 1E2
        return float('inf')

    def getParam(self) -> ParameterReader:
        return self.instance 
     
    def getOutput(self) -> str:
        return self.output

    def getRunTime(self) -> float:
        return round(self.time * 1E2) / 1E2

    def getIterations(self) -> int:
        return self.iter

    def stoppingCriteriaMet(self):
        
        return not (self.time < self.timeLimit and self.iter < self.iterLimit and self.gap(self.BKS, self.bestValue) > 0.001)
    
    
    def decodeBasedOnEdgePrediction(self, predictions):
        '''
        This function only use edge predictions to select the node and edge 
        '''
        ## categorize based on the nodes
        predictions = [predictions[i:i + self.test_data[0].s] for i in range(0, len(predictions), self.test_data[0].s)]
                
        # select the node first
        ## normalize for distance 
        smoothingCoe =  lambda x: math.exp(-0.1 * ((len(predictions) - x )-20)) # (n_inx + 1)/len(predictions) lambda x: 1 #
        
        ## normalize for exploration frequency 
        for i in range(len(predictions)):
            for m in range(len(predictions[i])):
                if (i,m) in self.nodeMoveFrequency:
                    predictions[i][m] = predictions[i][m] / math.exp(self.nodeMoveFrequency[(i,m)]) #TODO is the measure good?
        
        # Selcet the node
        nodeweights  = [sum(a) * smoothingCoe(n_inx)  for n_inx, a in enumerate(predictions)]
        self.selecedNode = self.rand.choices(list(range(len(nodeweights))), weights=nodeweights, k=1)[0]
        # Select the move 
        movesP = predictions[self.selecedNode]
        self.selectedMove = self.rand.choices(list(range(len(movesP))), weights=movesP, k=1)[0]
        
    def decodeBasedOnBothPrediction(self, nodePredictions, edgePredictions):
        
        nHeuristics = self.test_data[0].s
        edgePredictions = [edgePredictions[i:i + nHeuristics] 
                           for i in range(0, len(edgePredictions), nHeuristics)]
        
        ## normalize for exploration frequency for edge-node selection
        for i in range(len(edgePredictions)):
            for m in range(len(edgePredictions[i])):
                if (i,m) in self.nodeMoveFrequency:
                    edgePredictions[i][m] = edgePredictions[i][m] / math.exp(self.nodeMoveFrequency[(i,m)]) #TODO is the measure good?
        
        ## normalize for distance for node selection
        smoothingCoe =  lambda x: math.exp(-0.1 * ((len(nodePredictions) - x )-20)) # (n_inx + 1)/len(predictions) lambda x: 1 #
        # Selcet the node
        nodeweights  = [a * smoothingCoe(n_inx)  for n_inx, a in enumerate(nodePredictions)]
        
        for i in range(len(nodePredictions)):
            if np.sum(edgePredictions[i])==0:
                nodeweights[i]=0.0
        self.selecedNode = self.rand.choices(list(range(len(nodeweights))), weights=nodeweights, k=1)[0]
        # Select the move 
        movesP = edgePredictions[self.selecedNode]
        self.selectedMove = self.rand.choices(list(range(len(movesP))), weights=movesP, k=1)[0]

    def simpleDecoding(self, nodePredictions, edgePredictions):
        t = nodePredictions.copy()
        nHeuristics = self.test_data[0].s
        edgePredictions = [edgePredictions[i:i + nHeuristics] 
                           for i in range(0, len(edgePredictions), nHeuristics)]
        
        ## normalize for exploration frequency for edge-node selection
        for i in range(len(edgePredictions)):
            for m in range(len(edgePredictions[i])):
                if (i,m) in self.nodeMoveFrequency:
                    #edgePredictions[i][m] = edgePredictions[i][m] / math.exp(self.nodeMoveFrequency[(i,m)]) #TODO is the measure good?
                    edgePredictions[i][m] = 0 if  self.nodeMoveFrequency[(i,m)]>=1 else edgePredictions[i][m] #TODO is the measure good?

        for i in range(len(nodePredictions)):
            if np.sum(edgePredictions[i])==0:
                nodePredictions[i]=0.0
        if np.all(nodePredictions == 0) or self.iter <= self.focusePeriod + self.lastIter2Global:
           self.selecedNode = len(nodePredictions) -1
        else: 
            self.selecedNode = self.rand.choices(list(range(len(nodePredictions))), weights=nodePredictions, k=1)[0]

        # Select the move 
        movesP = edgePredictions[self.selecedNode]
        if np.all(movesP == 0):
            #print("all moves have 0 probs")
            self.selectedMove = self.rand.choices(list(range(len(movesP))), k=1)[0]
        else:
            self.selectedMove = self.rand.choices(list(range(len(movesP))), weights=movesP, k=1)[0]

    def greedyDecoding(self, predictions):
        nHeuristics = self.test_data[0].s
        predictions = [predictions[i:i + nHeuristics] 
                           for i in range(0, len(predictions), nHeuristics)]
        
        bestMoveValue = 0
        for n_inx, n_values in enumerate(predictions):            
            move_inx , max_value = max(enumerate(n_values), key=lambda pair: pair[1])
            if max_value > bestMoveValue:
                bestMoveValue = max_value
                bestMove = move_inx
                bestNode = n_inx
            
        self.selecedNode = bestNode
        self.selectedMove = bestMove
        

    # Run the move network on the last (active) basin of a sample only, and return predictions
    # laid out like those for the whole sample: zeros for the older basins, which the caller masks.
    def activeBasinInference(self, sample : Sample) -> np.ndarray :
        N = int(sample.n.sum()) ; S = sample.s ; b = len(sample.n) - 1
        n0 = int(sample.n[:b].sum()) ; n1 = N
        m0 = int(sample.m[:b].sum())
        l  = int(np.asarray(sample.l).reshape(-1)[0])
        e  = sample.e[m0:].copy() ; e[:, :2] -= n0
        active = Sample(n=sample.n[b:].copy(), m=sample.m[b:].copy(), l=np.array([l]), s=S,
                        u_dim=sample.u_dim, v_dim=sample.v_dim,
                        u=sample.u[n0:].copy(), v=sample.v[n0 * l:].copy(), e=e,
                        i_ptr=None, n_arr=None, g_dst=None, m_bst=None, t=None)
        o = self.student(active) if self.studentSite else model_inference([active,], self.model, device_ids=[self.device_id,])[0]
        out = np.zeros(N + N * S, dtype=o.dtype)
        out[n0:n1] = o[: n1 - n0]
        out[N + n0 * S :] = o[n1 - n0 :]
        return out

    # This routine predicts the most promising edge and heuristic pairs for PSG dig-in
    # Type either "PSG2" or "PSG3"
    def predictMove(self, type : str = "PSG3") -> typing.Tuple[ int, int ] :
        assert type.lower() == "PSG2".lower() or type.lower() == "PSG3".lower() , "unknown predict move type, should be either PSG2 or PSG3"
        psg3 = self.history.sample()
        local_area = psg3.n[:-1].sum()

        # Perform inference
        if type.lower() == "PSG2".lower() :
            # Convert input sample from PSG3 into PSG2
            (vertices_map, psg2) = self.history.psg3to2(psg3)

            # Call inference
            if self.activeBasinOnly :
                predictions = [self.activeBasinInference(psg2)]
            else :
                predictions = model_inference([psg2,], self.model, device_ids=[self.device_id,])

            # Inflate predictions
            node_predictions = np.zeros(shape=(psg3.n.sum()), dtype=predictions[0].dtype)
            node_predictions[vertices_map] = (predictions[0][: psg2.n.sum()])[:]
            edge_predictions = np.zeros(shape=(psg3.n.sum(), psg3.s), dtype=predictions[0].dtype)
            edge_predictions[vertices_map] = (predictions[0][psg2.n.sum() :].reshape(-1, psg2.s))[:]
        else              :
            predictions = model_inference([psg3,], self.model)
            node_predictions = predictions[0][: psg3.n.sum()]
            edge_predictions = predictions[0][psg3.n.sum() :].reshape(-1, psg3.s)

        # Mask all nodes from past local searches
        node_predictions[: local_area] = 0.
        # Mask used edges
        edges = psg3.e[psg3.e[:, 0] >= local_area, :]
        edge_predictions[edges[:, 0], edges[:, 2]] = 0.
        # Mask uphill edges
        objective = self.history.get_cost(len(self.history) - 1)
        edges_mask = objective[edges[:, 0] - local_area] <= objective[edges[:, 1] - local_area]
        edge_predictions[edges[edges_mask, 1], :] = 0.

        # Conditioned probability
        conditional_preditions = node_predictions[:, np.newaxis] * edge_predictions
        (selected_node, selected_move) = np.unravel_index(np.argmax(conditional_preditions), conditional_preditions.shape)

        # Check if we can do a move at all
        if conditional_preditions[selected_node, selected_move] == 0.0 :
            # Try to rescue the situation allowing a random node selection
            node_predictions[local_area :] = 1.
            conditional_preditions = node_predictions[:, np.newaxis] * edge_predictions
            (selected_node, selected_move) = np.unravel_index(np.argmax(conditional_preditions), conditional_preditions.shape)
            # If it is not fixable try a random direction
            if conditional_preditions[selected_node, selected_move] == 0.0 :
                edge_predictions = np.random.rand(*edge_predictions.shape)
                edge_predictions[edges[:, 0], edges[:, 2]] = 0.
                edge_predictions[edges[edges_mask, 1], :] = 0.
                conditional_preditions = node_predictions[:, np.newaxis] * edge_predictions
                (selected_node, selected_move) = np.unravel_index(np.argmax(conditional_preditions), conditional_preditions.shape)
                # The second rescuing attempt - total random
                if conditional_preditions[selected_node, selected_move] == 0.0:
                    return (-1, -1, -1) # Everything failed

        return (local_area, selected_node, selected_move)


    # Random untried move on the lowest-cost live solution of the active basin, without the
    # network; the same masks as predictMove. Returns (-1, -1, -1) if no move is left.
    def lowestNodeRandomMove(self) -> typing.Tuple[ int, int, int ] :
        local_area = sum(int(s.n[0]) for s in self.history[:-1])
        cost = self.history.get_cost(len(self.history) - 1)
        legal = np.ones((cost.size, self.adapter.n_moves), dtype=bool)
        edges = self.history[-1].e
        legal[edges[:, 0], edges[:, 2]] = False
        legal[edges[cost[edges[:, 0]] <= cost[edges[:, 1]], 1], :] = False
        live = np.flatnonzero(legal.any(axis=1))
        if live.size == 0 :
            return (-1, -1, -1)
        node = int(live[np.argmin(cost[live])])
        moves = np.flatnonzero(legal[node])
        return (local_area, local_area + node, int(moves[self.rand.randrange(moves.size)]))

    def predictNextHeuristic(self):
        return self.selectedMove
    

    def intialPhase(self, current):
        # The starting solution is the root of the first basin
        self.history.update(-1, self.adapter.n_moves, self.adapter.embed(current))
        # Short warm-up search; its trajectory becomes a chain in the first basin
        (self.best, chain) = self.adapter.warm_start(current, self.seed, self.phase1Iter)
        for (nId, (heuristicIndex, tmp_sol)) in enumerate(chain, start=1) :
            self.history.update(nId - 1, heuristicIndex, self.adapter.embed(tmp_sol))
    

    def searchKey(self, solution) -> float :
        f = getattr(self.adapter, "search_key", None)
        return float(f(solution)) if f is not None else float(self.adapter.embed(solution).u[0, 0])

    def descendRoot(self, root) :
        """First-improvement sweeps over all moves from the active basin's root, compared on
        the search key. Each kept step is stored as the child of the previous one, like the
        warm-start chain. Returns the search key of the last kept solution (the chain's minimum)."""
        current = self.adapter.new_solution(self.rand)
        self.adapter.copy_into(current, root)
        key = self.history.get_cost(len(self.history) - 1)[0]
        parent = 0
        for _ in range(self.descendRootSweeps) :
            improved = False
            for move_id in range(self.adapter.n_moves) :
                trial = self.adapter.new_solution(self.rand)
                self.adapter.copy_into(trial, current)
                self.adapter.set_rng(trial, self.rand) # copy_into also copies the source's generator, which is None for a beam landing
                self.adapter.apply_move(move_id, trial)
                trial_key = self.searchKey(trial)
                if trial_key < key :
                    self.history.update(parent, move_id, self.adapter.embed(trial))
                    parent = int(self.history[-1].n[0]) - 1
                    (current, key, improved) = (trial, trial_key, True)
                    if self.history[-1].n[0] >= self.history.MAX_SOLUTIONS :
                        return key
            if not improved :
                break
        return key

    def stallChoice(self) :
        """(local_area, node, move) chosen by the diagnostic policy, like predictMove.
        (-1, -1, -1) when no candidate is left."""
        basin = len(self.history) - 1
        keys = np.asarray(self.history.get_cost(basin))
        local_area = int(sum(int(self.history[i].n[0]) for i in range(basin)))
        get = lambda i : self.history.get_solution(basin, i, self.adapter.new_solution(self.rand))
        choice = self.stall.choose(get, keys, self.rand)
        if choice is None :
            return (-1, -1, -1)
        (node, move) = choice
        self.stall.tried.add((node, move))
        return (local_area, local_area + node, move)

    def stallStep(self, parent : int, move : int, sol) :
        """Apply the chosen move with its rollout seed, store it, then sweep once (the same in
        every diagnostic arm) and store the kept steps as a chain below it."""
        self.stall.apply(sol, move)
        key_move = self.searchKey(sol)
        self.history.update(parent, move, self.adapter.embed(sol))
        key = self.stallDescend(sol, key_move)
        self.stall.check(key_move, key)

    def stallDescend(self, sol, key : float) -> float :
        """Sweep from sol (the basin's newest solution) until a sweep makes no improvement, so
        the next decision is taken at a stall; kept steps are stored as a chain. Returns the
        last key."""
        steps = True
        while steps and self.history[-1].n[0] < self.history.MAX_SOLUTIONS :
            steps = self.stall.sweep_chain(sol)
            for (m, trial, key) in steps :
                self.history.update(int(self.history[-1].n[0]) - 1, m, self.adapter.embed(trial))
                if self.history[-1].n[0] >= self.history.MAX_SOLUTIONS :
                    break
            if steps :
                sol = steps[-1][1]
        return key

    def accept(self, current, tmp):
        
        if (self.alwaysAccept):
            return True
        
        prob = math.exp(-1.0 / self.temperature * (self.adapter.cost(tmp) - self.adapter.cost(current)))
        if self.rand.random() < prob and prob!=1:
            return True
        return False
        
    # Solver routine
    def solve(self, verbose : bool = True) :
        # Get problem data
        self.module.prepare()
        self.history._init_constants(NUMBER_NODES=self.adapter.n_elements,
                                     MAX_SAMPLES=self.maxPSGsamples, MAX_SOLUTIONS=self.maxPSGsolutions,
                                     adapter=self.adapter)

        # Print info
        self.setSeed(self.seed)
        self.adapter.set_rng(self.best, self.rand)
        if verbose :
            self.print(self.instance.info() + "\n\n")
            self.print(self.addLine() + "\n")
            self.print(f"running {self.algorithmName()}\n")
            self.print(self.addLine() + "\n\n")


        if self.initiated ==0: # Initial solution
            self.adapter.initial_solution(self.best)
        
        current = self.adapter.new_solution()
        self.adapter.copy_into(current, self.best)
        local_best = self.adapter.cost(current)
        self.bestValue = local_best

        # This is deactivated for now
        self.temperature = -self.bestValue * 0.05 / 100 / math.log(0.5)
        # self.initWeights() 
        # totals, scores = self.initMapping()
        
        self.intialPhase(current)   

        if verbose :
            self.print(self.toTable("time", 12) + "|" + self.toTable("Iteration", 10) + "|" +
                       self.toTable("best", 18) + "|" + self.toTable("ID | current", 18) + "|" +
                       self.toTable("tmp", 18) + "|" + self.toTable("Heuristic", 5) +  "|" + self.toTable("Result", 20) )
            self.print("-" * 92 + "\n")

        # The main loop
        start_time = time.time()
        self.iter = 0
        no_jumps = 0
        no_update = 0
        indx_min = np.argmin(self.history.get_cost(len(self.history) - 1))
        self.bestValue = self.history.get_cost(len(self.history) - 1)[indx_min] ; self.bestRoute = self.history.get_route(len(self.history) - 1, indx_min) # ToDo: save best solution in the history
        local_minimums = [self.bestValue,]
        fresh = True
        noNetwork = self.descendRootNoNetwork and self.descendRootSweeps > 0
        if noNetwork :
            no_update = float('inf') # no network moves: leave the warm-start basin at once
        self.stall = None
        if self.stallPolicy != "network" :
            from stall_policy import StallPolicy
            self.stall = StallPolicy(self.adapter, self.stallPolicy, self.stallCandidates, self.stallFree, self.stallGate)
            self.stall.charge = self.stallCharge ; self.stall.top_k = self.stallTopK
        clockEveryIter = self.descendRootSweeps > 0 or self.stall is not None
        if self.moveStudent and self.problem_type in STUDENT_PROBLEMS :
            from student import Student
            w = STUDENT_WEIGHTS if self.moveStudent is True or self.moveStudent in (1, "1", "true") else str(self.moveStudent)
            self.student = Student(w if path.isabs(w) else path.join(path.dirname(path.dirname(path.abspath(__file__))), w))
        basinStart = True
        while not self.stoppingCriteriaMet():
            self.iter += 1
            no_update += 1
            if clockEveryIter :
                # with diagnostic options some iterations make no move (jumps and descents
                # only), so the clock must advance on every iteration, not just after moves
                self.time = time.time() - start_time - (self.stall.free_seconds if self.stall is not None else 0.)
                if time.time() - start_time > self.stallWallLimit :
                    self.stallCapped = True
                    break
                if self.stoppingCriteriaMet() :
                    break

            # Heat-map agents
            if no_update >= 12 or self.history[-1].n == self.history.MAX_SOLUTIONS : # Apply heat-map
                jump_iter = self.noNetworkIterPerBasin * (no_jumps + 1) if noNetwork else self.iter
                (sol, kind) = self.module.jump(self.history, self.bestRoute, jump_iter, no_jumps, self.rand)
                if verbose :
                    if kind == "beam" : print("Constrained beam search at iteration : ", self.iter, "new cost :", self.adapter.cost(sol))
                    else              : print("jump at iteration : ", self.iter, "new cost :", self.adapter.cost(sol))
                # Store new item in the history
                self.history.update(-1, self.adapter.n_moves, self.adapter.embed(sol))
                local_minimums.append(self.history.get_cost(len(self.history) - 1)[0])
                if local_minimums[-1] < self.bestValue :
                    self.bestValue = local_minimums[-1] ; self.bestRoute = self.history.get_route(len(self.history) - 1, 0) # ToDo: save best solution in the history
                if self.descendRootSweeps > 0 :
                    key = self.descendRoot(sol)
                    if key < local_minimums[-1] :
                        local_minimums[-1] = key
                        if key < self.bestValue :
                            last = self.history[-1].n[0] - 1
                            self.bestValue = self.history.get_cost(len(self.history) - 1)[last] ; self.bestRoute = self.history.get_route(len(self.history) - 1, last)
                if self.stall is not None :
                    # the first decision of the basin must also come at a stall
                    last = int(self.history[-1].n[0]) - 1
                    end = self.history.get_solution(len(self.history) - 1, last, self.adapter.new_solution(self.rand))
                    key = self.stallDescend(end, self.history.get_cost(len(self.history) - 1)[last])
                    if key < local_minimums[-1] :
                        local_minimums[-1] = key
                        if key < self.bestValue :
                            last = self.history[-1].n[0] - 1
                            self.bestValue = self.history.get_cost(len(self.history) - 1)[last] ; self.bestRoute = self.history.get_route(len(self.history) - 1, last)
                    self.stall.new_basin()
                no_update = float('inf') if noNetwork else 0
                basinStart = True
                no_jumps += 1
                fresh = True
            # Hyper-heuristic agent
            else                                                                      : # Apply move
                # Construct the solution
                if self.stall is not None :
                    (local_area, predictedNode, predictedMove) = self.stallChoice()
                elif self.moveFreshOnly and not fresh :
                    (local_area, predictedNode, predictedMove) = self.lowestNodeRandomMove()
                else :
                    self.studentSite = self.student is not None and no_jumps > 0 and not basinStart
                    (local_area, predictedNode, predictedMove) = self.predictMove(type="PSG2")
                    self.studentSite = False
                basinStart = False
                if local_area == -1 and predictedNode == -1 and predictedMove == -1 :
                    # We are at the local minimum, no local steps around - force a jump
                    no_update = float('inf')
                    continue

                # Apply the move (heuristic on the selected sol)
                sol = self.adapter.new_solution(self.rand)
                sol = self.history.get_solution(len(self.history) - 1, predictedNode - local_area, sol)
                if self.stall is not None :
                    self.stallStep(predictedNode - local_area, predictedMove, sol)
                else :
                    self.adapter.apply_move(predictedMove, sol)
                    # Save the new result in the history
                    self.history.update(predictedNode - local_area, predictedMove, self.adapter.embed(sol))

                # Get the cost and classify it
                costs = self.history.get_cost(len(self.history) - 1)
                (parent_cost, current_cost) = (costs[predictedNode - local_area], costs[-1])
                fresh = current_cost < parent_cost
                if current_cost < local_minimums[-1] :
                    no_update = 0
                    local_minimums[-1] = current_cost
                    if current_cost < self.bestValue :
                        # We found new global best !!!
                        self.bestValue = current_cost ; self.bestRoute = self.history.get_route(len(self.history) - 1, costs.size - 1) # ToDo: save best solution in the history
                        whatHappend = "New best!"
                    else :
                         whatHappend = "Improoved"
                else :
                    whatHappend = "Pass"

                self.time = time.time() - start_time - (self.stall.free_seconds if self.stall is not None else 0.)
                if verbose :
                    self.print(self.toTable(f"{self.time:.2f}", 12) + "|" +
                               self.toTable(str(self.iter), 10) + "|" +
                               self.toTable(f"{self.bestValue:.2f}", 18) + "|" +
                               self.toTable(f"{predictedNode - local_area} | {self.history.get_cost(len(self.history) - 1)[predictedNode - local_area]:.2f}", 18) + "|" +
                               self.toTable(f"{self.history.get_cost(len(self.history) - 1)[-1]:.2f}", 18) + "|" +
                               self.toTable(str(predictedMove), 5) + "|" +
                               self.toTable(whatHappend, 20))

        self.best = self.adapter.decode(self.bestRoute, self.adapter.new_solution(self.rand))
        self.status = self.adapter.is_feasible(self.best)
        if verbose :
            self.print("-" * 96 + "\n\n")


    def isFeasible(self) -> bool:
        return self.status

    def setOutput(self, set: bool):
        self.set = set

    def toTable(self, str_value: str, length: int) -> str:
        """
        Add spaces to input string if length is less than specified length
        """
        if len(str_value) < length:
            str_value += ' ' * (length - len(str_value))
        return str_value

    def print(self, str_value: str):
        """
        Function for printing: system output and/or output string
        """
        if self.set:
            print(str_value)
        self.output += str_value

    def addLine(self) -> str:
        """
        This is a line for the output
        """
        return '*' * 80

    def printSolution(self):
        """
        Print solution details
        """
        self.print(f"feasible solution: {self.status}")
        self.print(f"total cost: {round(self.bestValue * 1E2) / 1E2}")
        self.print(f"total time: {self.time}\n")
        if self.status:
            for route in self.best.getRoutes():
                self.print(f"{route}")

    def getBestRoutes(self) -> list[list[int]]:
        return [list(route) for route in self.best.getRoutes()]

    def getBestTimes(self) -> list[list[float]]:
        return [list(times) for times in self.best.getRouteTimes()]


    ## The outdate funtions

    def gap(self, value1, value2):
        if value1 == -1:
            return 100
        return (value2 - value1) / value1
    
    def updateProbabilities(self, totals, scores):
        for i in range(self.nRemoval):
            value = scores[f"R{i}"] / totals[f"R{i}"] if totals[f"R{i}"] > 0 else self.removal[i]
            self.removal[i] = (1 - self.r) * self.removal[i] + self.r * value
        total_removal = sum(self.removal.values())
        for i in range(self.nRemoval):
            self.removal[i] /= total_removal

        for i in range(self.nInsertion):
            value = scores[f"I{i}"] / totals[f"I{i}"] if totals[f"I{i}"] > 0 else self.insertion[i]
            self.insertion[i] = (1 - self.r) * self.insertion[i] + self.r * value
        total_insertion = sum(self.insertion.values())
        for i in range(self.nInsertion):
            self.insertion[i] /= total_insertion

    def updateScores(self, indexes: list[int], type_update: int, totals: dict[str, int], scores: dict[str, float]):
        rem = f"R{indexes[0]}"
        ins = f"I{indexes[1]}"

        totals[rem] = totals.get(rem, 0) + 1
        totals[ins] = totals.get(ins, 0) + 1

        if type_update > -1:
            scores[rem] = scores.get(rem, 0.0) + self.sigma[type_update]
            scores[ins] = scores.get(ins, 0.0) + self.sigma[type_update]

    
    def initMapping(self):
        """
        Initializes the mapping for totals and scores.
        
        Args:
            totals (dict): Dictionary to store total counts.
            scores (dict): Dictionary to store scores.
        """
        totals = {}
        scores = {}

        # Add values for removal heuristics
        for i in range(-1, self.nRemoval):
            totals[f"R{i}"] = 0
            scores[f"R{i}"] = 0.0

        # Add values for insertion heuristics
        for i in range(-1, self.nInsertion):
            totals[f"I{i}"] = 0
            scores[f"I{i}"] = 0.0
            
        return totals , scores

    def initWeights(self):
        """
        Initializes weights for removal and insertion heuristics.
        """
        # Initialize weights for removal heuristics
        self.removal = {i: 1.0 / self.nRemoval for i in range(self.nRemoval)}

        # Initialize weights for insertion heuristics
        self.insertion = {i: 1.0 / self.nInsertion for i in range(self.nInsertion)}




def clamp_outliers(values, factor=20, extra=10):

    arr = np.array(values, dtype=float)
    if arr.size == 0:
        return arr, np.array([], dtype=int)

    min_val    = arr.min()
    threshold  = factor * min_val
    non_out    = arr[arr <= threshold]
    # if everything is an outlier, fall back to min_val
    max_non_out = non_out.max() if non_out.size > 0 else min_val

    out_idx    = np.where(arr > threshold)[0]
    arr[out_idx] = max_non_out + extra
    return arr, out_idx
