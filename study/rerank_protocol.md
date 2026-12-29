# Exploratory post-processing experiment

The primary training result is known. The following idea is an additional, post-hoc experiment, specified before testing any re-scoring on model outputs. It cannot change the primary conclusion.

## Question

Can alternative paths help correct a local model at inference? Take only the frozen, supervised CE model from each split. For a pair of checked paths p, q, consider an edge e on p but not q. Write p = a e b and restrict the kernels to their observed (non-absorbing) rows and columns. The score matrix for e receives the vote

    A_a^T A_q A_b^T .

An empty prefix or suffix is the identity. Each vote omits the scored edge. This is the derivative of the Frobenius inner product of the two path products with respect to that occurrence of e. Transpose is the adjoint used to bring evidence back to the endpoints of e. It does not assume an inverse correspondence. Both directions of the comparison contribute, skipping shared edges to prevent self-votes. Use the average V over comparisons that can vote for e. If none can vote, V = 0.

For each real row use the re-scored vector (P + beta [V,0]) / (1 + beta sum_j V_j). Low surviving mass limits the change in ambiguous or occluded regions. This combination is heuristic. Different paths can share most of their evidence and transpose does not impose a probabilistic reverse model. A re-scored model uses the full buffered clip, which includes future frames.

## Evaluation

1. Reuse CE seeds 11, 23, 47. Test the standard and triangle-free synthetic graphs and the seven detector folds of MOT17. Neither ID features nor additional training data are supplied. Label and architecture controls are unchanged. This is offline association.
2. Compare no votes, first-source-only DFS, triangles, one set of random pairs matched to DFS per endpoint, DFS, and the tree that minimizes the uniform height bound. A second baseline uses all distinct pairs within a common cap of two hops per path. MC draws are fixed per seed (8700 + model seed) on each graph, shared by the validation and test sets. Use a fresh held-out test sample for any subsequent tuning beyond these choices.
3. Select beta from 0, 0.5, 2, 8, 32 by validation F1 at the frozen CE rejection threshold. Ties favor the smaller change. Report selected betas, inference coverage, the F1 change of each method, the gap-5 subgroup, and precision and recall. Count favorable and unfavorable changes in matched links. Always compare with the exact same CE weights and assignment rule. Real folds remain exploratory, with one validation scene per fold and overlapping training sets.
4. Include an unadjusted fixed beta of 2 as a sensitivity check. Check the calculation against independent finite differences on small maps. Path scores are computed with float32 for scale. No test tuning. Favorable results would indicate value of evidence from other frames for the frozen system. They do not establish that a particular verification basis is necessary or that full tracking scores improve.
