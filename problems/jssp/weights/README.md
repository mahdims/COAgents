# Frozen job shop models

- `slim_ptrnet_b256.pt`: the SLIM pointer network (Corsini et al., NeurIPS 2024), checkpoint `checkpoints/PtrNet-B256.pt` of github.com/AndreaCorsini1/SelfLabelingJobShop (SHA-256 of the original file starts d97f82fff3fb5231). The original stores the decoder as a pickled module. It was loaded once, with torch's weights-only loader and only the classes it references allowed, and re-saved as two plain state dicts plus the constructor arguments. Load it with `problems.jssp.slim.load_slim()`.

The authors publish no licence file. Mahdi decided to use the weights (docs/ideas/jssp-integration-design.md, decision D3).
