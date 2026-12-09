# Block 9–20 priority measurements

The study uses the same final Pythia 6.9B weight files, tokenizer, PyTorch and Transformers versions as I2. The new Vast instance uses an RTX 4080 SUPER. The first hardware comparison gave a 0.1016-logit discrepancy against the old 0.10 threshold. Record historical logit differences and candidate-choice disagreements for every prompt. On the eight frozen example triplets, require bitwise equality between instrumented and uninstrumented forwards on the 4080. Use native reconstruction checks on every prompt and record the actual GPU in all new artifact identities.

| Priority | Measurement | Evidence |
| --- | --- | --- |
| P0 | All 384 heads | Save both candidate projections, both query anchors, every source token, attention probabilities and branch decomposition on every matched triplet. |
| P0 | Q/K/V | Save post-rotary Q vectors at the observation and answer queries. Save post-rotary K and native V at those two positions and the matching and other answer tokens in both rule slots. Save the paired Q and K contribution to centered attention scores for every role. Compare vector RMS changes under observation and mapping flips. |
| P0 | Residual paths | Use the frozen discovery and held-out split. Project donor residual updates onto the recipient’s local Q, K and V derivatives by source role. Track the two edges of each three-head candidate sequence on the same held-out variants. |
| P0 | Block 20 | Decompose the mapping-driven change into attention, MLP, normalization and rounding. Rank individual heads by mean absolute paired change. Report each component’s dot product with the total paired change divided by the squared norm of that total, retaining signed shares. |
| P1 | Head and MLP interaction | Compose the selected donor head’s output, the local Jacobian of either of two discovery-selected MLPs, and the derivative of a recipient head. Include comparison with the direct path. |
| P1 | Source-role consistency | Check whether a head favors the matching clause under both variants of each observation or mapping flip. For validity, use the 512 locked pairs alternating which physical slot is active, with the same contents. In the registry condition the source K/V prefix must match exactly. Report inline and registry cues separately. |
| P1 | Groups of heads | Use Ward clustering with six groups on the discovery originals, with standardized features for the candidate writes, role weights, and observation/mapping sensitivity across conditions. Assign held-out fingerprints to the discovery centroids and report agreement. Treat the groups as descriptive. |
| P2 | Causal pathway validation | Apply the existing G-M2 and scope prerequisites. The current evidence scores 72.27% on G-M2 against 80%, and 5.00% on paired scope. Path patching remains pending. |

The same calibration corpus fits the full tuned lens across the window. State 8 is the input boundary for block 9 and state 32 supplies the training target. Detailed storage, reconstruction and selection rules are in the [window tracing protocol](window_trace_protocol.md).
